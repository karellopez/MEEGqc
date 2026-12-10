"""Head motion during a MEG recording, from continuous head localization.

Where the positions come from:

* **MEGIN (cHPI coils)**: MNE fits the coils' magnetic dipoles in short
  windows (``mne.chpi``). That only works on the recording as acquired:
  MaxFilter's SSS/tSSS (and its movement compensation or HPI subtraction)
  removes or distorts the coil signals, and MNE then fits every window, finds
  none good, and returns nothing after a long time (an 827 s recording took
  many minutes). So the coils are first fitted in a handful of short windows
  spread over the recording; when too few of them fit three coils, no
  estimate is attempted and the reason is given. The estimate itself runs a
  minute at a time and stops when the fits stay bad.
* **CTF**: the system records the coil positions itself (``HLC`` channels).
* **KIT**: marker coils, when the system measured them continuously.

What is measured (``HeadMotion`` table, one row per second):

* translation of the head (the origin of head coordinates, between the ears)
  and rotation, both relative to the start of the recording;
* framewise displacement (FD) as MRIQC computes it (Power et al. 2012): the
  summed absolute changes of the three translations and of the three
  rotations, rotations turned into millimeters on a sphere of
  ``fd_radius_mm``, between consecutive seconds;
* the head's position in the device, which is what decides whether runs can
  be compared or combined without a head-position transformation.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import mne
import numpy as np
import pandas as pd

from meg_qc.calculation.loading import load_data
from meg_qc.plotting.universal_plots import QC_derivative
from meg_qc.timing import format_duration

#: Defaults of the ``[Head_movement]`` settings (see settings.ini).
DEFAULTS = {
    'chpi_step': 0.1,
    'gof_limit': 0.98,
    'dist_limit_mm': 5.0,
    'probe_windows': 8,
    'min_fit_fraction': 0.5,
    'displacement_threshold_mm': 5.0,
    'fd_threshold_mm': 1.0,
    'fd_radius_mm': 50.0,
}

#: MaxFilter's SSS job codes (mne.io.constants FIFFV_SSS_JOB_*).
_SSS_JOBS = {2: 'SSS', 3: 'a transformation to another sensor array',
             5: 'movement compensation', 6: 'movement compensation',
             10: 'tSSS'}


# ── what processing the recording went through ───────────────────────────

def _maxwell_steps(max_info: dict):
    """The Maxwell filtering steps one entry of a recording's processing
    history records (its SSS job, tSSS); None for an entry without any."""
    sss = max_info.get('sss_info') or {}
    if not sss and not max_info.get('max_st'):
        return None
    steps = []
    job = sss.get('job')
    if job in _SSS_JOBS:
        steps.append(_SSS_JOBS[job])
    elif sss:
        steps.append('SSS')
    if max_info.get('max_st'):
        steps.append('tSSS')
    return steps


def maxfilter_history(info) -> str:
    """What MaxFilter (or MNE's Maxwell filter) did to this recording, in
    words, or ``''`` when its history records no Maxwell filtering."""
    done = []
    creator = ''
    for entry in info.get('proc_history') or []:
        max_info = entry.get('max_info') or {}
        steps = _maxwell_steps(max_info)
        if steps is None:
            continue
        creator = creator or str(entry.get('creator') or '').strip()
        done += steps
    if not done:
        return ''
    unique = list(dict.fromkeys(done))
    return f"{creator or 'Maxwell filtering'} ({', '.join(unique)})"


def _hpi_frequencies(info) -> np.ndarray:
    try:
        freqs, _, _ = mne.chpi.get_chpi_info(info, on_missing='ignore')
    except Exception:
        return np.array([])
    return np.asarray(freqs, dtype=float)


# ── estimating positions ─────────────────────────────────────────────────

def _rigid_fit(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rotation ``R`` and translation ``t`` with ``dst ~ R @ src + t`` (least
    squares, Kabsch)."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, cd - rot @ cs


def _fit_errors(dev_rrs: np.ndarray, head_rrs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rot, trans = _rigid_fit(dev_rrs, head_rrs)
    return rot, trans, np.linalg.norm(dev_rrs @ rot.T + trans - head_rrs, axis=1)


def choose_coils(locs: dict, head_rrs: np.ndarray, *, gof_limit: float, dist_limit: float) -> Tuple[int, ...]:
    """The coils used for every head position of the recording.

    MNE picks the coils afresh at each time point, keeping those that fit the
    digitization best. When the coils were digitized a few millimeters off
    (two CamCAN coils by 2.7 and 4.6 mm), two subsets fit about equally well
    and MNE alternates between them: the head seems to jump by 2 mm every few
    seconds while it lies still. So one subset is chosen for the whole
    recording: the one with the most coils whose fit stays within
    ``dist_limit`` at the median time point (the smaller error between subsets
    of the same size)."""
    from itertools import combinations

    gofs, rrs = np.asarray(locs['gofs']), np.asarray(locs['rrs'])
    n_coils = head_rrs.shape[0]
    sample = np.unique(np.linspace(0, len(gofs) - 1, min(len(gofs), 120)).astype(int))
    for size in range(n_coils, 2, -1):
        scored = []
        for subset in combinations(range(n_coils), size):
            cols = list(subset)
            usable = [i for i in sample if np.all(gofs[i, cols] >= gof_limit)]
            if len(usable) < max(3, len(sample) // 2):
                continue
            worst = np.median([_fit_errors(rrs[i, cols], head_rrs[cols])[2].max() for i in usable])
            if worst <= dist_limit:
                scored.append((worst, subset))
        if scored:
            return min(scored)[1]
    return ()


def positions_from_locs(info, locs: dict, *, gof_limit: float, dist_limit: float) -> np.ndarray:
    """Head positions (MNE's columns ``t, q1, q2, q3, x, y, z, gof, err, v``)
    from the coils' fitted positions, with one subset of coils for the whole
    recording (:func:`choose_coils`). A time point where a coil of that subset
    does not fit is left out."""
    from mne.chpi import _get_hpi_initial_fit
    from mne.transforms import rot_to_quat

    head_rrs = np.asarray(_get_hpi_initial_fit(info, verbose='error'), dtype=float)
    subset = choose_coils(locs, head_rrs, gof_limit=gof_limit, dist_limit=dist_limit)
    if not subset:
        return np.zeros((0, 10))
    cols = list(subset)
    rows, last = [], None
    for t, rrs, gofs in zip(locs['times'], np.asarray(locs['rrs']), np.asarray(locs['gofs'])):
        if np.any(gofs[cols] < gof_limit):
            continue
        rot, trans, errs = _fit_errors(rrs[cols], head_rrs[cols])
        if errs.max() > dist_limit:
            continue
        v = 0.0 if last is None else float(np.linalg.norm(trans - last[1]) / max(t - last[0], 1e-6))
        rows.append(np.concatenate([[t], rot_to_quat(rot), trans, [np.mean(gofs[cols])],
                                    [np.mean(errs)], [v]]))
        last = (t, trans)
    return np.array(rows, dtype=float) if rows else np.zeros((0, 10))


class HeadPositionUnavailable(Exception):
    """No head positions for this recording; the message says why."""


def _concat_locs(parts: List[dict]) -> dict:
    keys = ('times', 'rrs', 'gofs', 'moments')
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}


def _fits_three(gofs: np.ndarray, gof_limit: float) -> np.ndarray:
    """For each fit time: did at least three coils reach ``gof_limit``?"""
    return (np.asarray(gofs) >= gof_limit).sum(axis=1) >= 3


def probe_chpi(raw, *, n_windows: int, gof_limit: float) -> Tuple[float, float]:
    """Fit the cHPI coils in ``n_windows`` short windows spread over the
    recording. Returns ``(share of windows where three coils fit, median
    goodness of fit)``. A few seconds, whatever the recording's length."""
    duration = float(raw.times[-1])
    margin = min(2.0, duration / 10.0)
    span = max(duration - 2 * margin, 0.5)
    step = span / max(n_windows - 1, 1)
    amps = mne.chpi.compute_chpi_amplitudes(raw, t_step_min=max(step, 0.01), tmin=margin,
                                            tmax=margin + span, verbose='ERROR')
    locs = mne.chpi.compute_chpi_locs(raw.info, amps, verbose='ERROR')
    gofs = np.asarray(locs['gofs'])
    if gofs.size == 0:
        return 0.0, 0.0
    return float(np.mean(_fits_three(gofs, gof_limit))), float(np.median(gofs))


def _probed(raw, settings: dict, log, history: str) -> None:
    """A test fit of the cHPI coils on a few windows spread over the
    recording, said; HeadPositionUnavailable when too few fit (and the
    Maxwell filtering that very likely removed them, ``history``)."""
    gof_limit = float(settings['gof_limit'])
    need = float(settings['min_fit_fraction'])
    t0 = time.time()
    share, median_gof = probe_chpi(raw, n_windows=int(settings['probe_windows']), gof_limit=gof_limit)
    log(f'Head position: cHPI test fit on {int(settings["probe_windows"])} windows '
        f'({format_duration(time.time() - t0)}): three coils fit in {share:.0%} '
        f'(median goodness of fit {median_gof:.2f}).')
    if share < need:
        reason = (f'The cHPI coils could not be fitted: in {share:.0%} of '
                  f'{int(settings["probe_windows"])} test windows spread over the recording at '
                  f'least three coils reached a goodness of fit of {gof_limit:g} (median '
                  f'{median_gof:.2f}; {need:.0%} needed).')
        if history:
            reason += (f' The recording was processed with {history}, which removes or '
                       'distorts the coil signals: head position needs the recording as acquired.')
        raise HeadPositionUnavailable(reason)


def _fitted_minute_by_minute(raw, settings: dict, log, history: str) -> list:
    """The cHPI coils fitted a minute at a time, each minute said; stopped
    (HeadPositionUnavailable) once two minutes or the whole recording show
    too few time points with three coils fitted."""
    gof_limit = float(settings['gof_limit'])
    need = float(settings['min_fit_fraction'])
    step = float(settings['chpi_step'])
    duration = float(raw.times[-1])
    parts, fitted, total = [], 0, 0
    start = 0.0
    while start < duration:
        stop = min(duration, start + 60.0)
        amps = mne.chpi.compute_chpi_amplitudes(raw, t_step_min=step, tmin=start, tmax=stop,
                                                verbose='ERROR')
        locs = mne.chpi.compute_chpi_locs(raw.info, amps, verbose='ERROR')
        if np.asarray(locs['gofs']).size:
            parts.append(locs)
            good = _fits_three(locs['gofs'], gof_limit)
            fitted += int(good.sum())
            total += int(good.size)
        log(f'Head position: {stop:.0f} of {duration:.0f} s fitted.')
        if total and stop >= min(duration, 120.0) and fitted / total < need:
            raise HeadPositionUnavailable(
                f'Stopped after {stop:.0f} of {duration:.0f} s: three coils fitted at only '
                f'{fitted / total:.0%} of the time points ({need:.0%} needed).'
                + (f' The recording was processed with {history}.' if history else ''))
        start = stop
    return parts


def _megin_positions(raw, settings: dict, log) -> Tuple[np.ndarray, str]:
    """Head positions from the cHPI coils of a MEGIN recording."""
    freqs = _hpi_frequencies(raw.info)
    if freqs.size == 0:
        raise HeadPositionUnavailable(
            'The recording has no continuous HPI (no cHPI coil frequencies in its header).')
    history = maxfilter_history(raw.info)
    _probed(raw, settings, log, history)
    parts = _fitted_minute_by_minute(raw, settings, log, history)
    if not parts:
        raise HeadPositionUnavailable('No cHPI fits could be made.')
    return _positions(raw.info, _concat_locs(parts), settings), 'cHPI coils fitted by MNE'


def _positions(info, locs: dict, settings: dict) -> np.ndarray:
    """Positions with one coil subset (see :func:`positions_from_locs`), or
    MNE's own choice per time point if that cannot be made."""
    gof_limit = float(settings['gof_limit'])
    dist_limit = float(settings['dist_limit_mm']) / 1000.0
    try:
        return positions_from_locs(info, locs, gof_limit=gof_limit, dist_limit=dist_limit)
    except Exception as exc:
        print(f'___MEGqc___: Head position: one coil subset could not be chosen ({exc}); '
              "using MNE's choice per time point.")
        return mne.chpi.compute_head_pos(info, locs, dist_limit=dist_limit, gof_limit=gof_limit,
                                         verbose='ERROR')


def head_positions(raw, settings: dict, log=print) -> Tuple[np.ndarray, str]:
    """``(positions, source)``: MNE's head positions (rows ``t, q1, q2, q3, x,
    y, z, gof, err, v``) and where they came from. Raises
    :class:`HeadPositionUnavailable` with the reason when there are none."""
    channel_names = set(raw.ch_names)
    if any(name.startswith('HLC00') for name in channel_names):
        locs = mne.chpi.extract_chpi_locs_ctf(raw, verbose='ERROR')
        head_pos = _positions(raw.info, locs, settings)
        source = 'CTF continuous head localization'
    elif _hpi_frequencies(raw.info).size:
        head_pos, source = _megin_positions(raw, settings, log)
    else:
        try:
            locs = mne.chpi.extract_chpi_locs_kit(raw, verbose='ERROR')
        except Exception:
            history = maxfilter_history(raw.info)
            raise HeadPositionUnavailable(
                'The recording has no continuous head localization (no cHPI coils, no '
                'CTF HLC channels, no continuous KIT marker coils).'
                + (f' It was processed with {history}.' if history else ''))
        head_pos = _positions(raw.info, locs, settings)
        source = 'KIT marker coils'
    head_pos = np.asarray(head_pos, dtype=float)
    if head_pos.size == 0 or head_pos.shape[0] < 2:
        raise HeadPositionUnavailable(
            'The coil positions could be read, but no three coils fitted their digitized '
            f'positions within {settings["dist_limit_mm"]:g} mm with a goodness of fit of '
            f'{settings["gof_limit"]:g} at two or more time points.')
    return head_pos, source


# ── measures ─────────────────────────────────────────────────────────────

def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Angle of the rotation taking ``rot_a`` to ``rot_b`` (arrays of 3x3)."""
    rel = np.einsum('nij,njk->nik', rot_b, np.transpose(rot_a, (0, 2, 1)))
    cos = (np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def motion_table(head_pos: np.ndarray, *, fd_radius_mm: float, sfreq_out: float = 1.0) -> pd.DataFrame:
    """Head motion once per second (``sfreq_out``), from MNE's positions.

    Columns: ``t`` (s); ``x``, ``y``, ``z`` (mm), where the head's origin is
    in the device, relative to the start; ``rot_x``, ``rot_y``, ``rot_z``
    (degrees), the head's orientation relative to the start, as a rotation
    vector; ``displacement`` (mm), how far the origin is from where it
    started; ``rotation`` (degrees), how far it has turned; ``fd`` (mm),
    framewise displacement since the previous second (MRIQC's definition)."""
    from scipy.spatial.transform import Rotation

    trans, rot, t = mne.chpi.head_pos_to_trans_rot_t(head_pos)
    # The head's origin in device coordinates: the inverse of device->head.
    origin = -np.einsum('nji,nj->ni', rot, trans) * 1000.0
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / sfreq_out) if t[-1] > t[0] else t[:1]
    # Positions hold between estimates (MNE keeps the last good one).
    idx = np.clip(np.searchsorted(t, grid, side='right') - 1, 0, len(t) - 1)
    origin, rot = origin[idx], rot[idx]
    # Orientation of the head in the device (device->head inverted).
    head_in_dev = Rotation.from_matrix(np.transpose(rot, (0, 2, 1)))
    rotvec = (head_in_dev * head_in_dev[0].inv()).as_rotvec(degrees=True)
    rel = origin - origin[0]
    step_t = np.vstack([np.zeros((1, 3)), np.diff(rel, axis=0)])
    step_r = np.vstack([np.zeros((1, 3)), np.diff(np.radians(rotvec), axis=0)])
    fd = np.abs(step_t).sum(axis=1) + float(fd_radius_mm) * np.abs(step_r).sum(axis=1)
    return pd.DataFrame({
        't': np.round(grid, 3),
        'x': rel[:, 0], 'y': rel[:, 1], 'z': rel[:, 2],
        'rot_x': rotvec[:, 0], 'rot_y': rotvec[:, 1], 'rot_z': rotvec[:, 2],
        'displacement': np.linalg.norm(rel, axis=1),
        'rotation': _rotation_angle_deg(np.repeat(rot[:1], len(rot), axis=0), rot),
        'fd': fd,
        'origin_x': origin[:, 0], 'origin_y': origin[:, 1], 'origin_z': origin[:, 2],
    })


def motion_metrics(table: pd.DataFrame, head_pos: np.ndarray, *, settings: dict,
                   source: str, duration_s: float) -> Dict:
    """The recording's head motion in a few numbers (``SimpleMetrics`` 'HEAD')."""
    disp_thr = float(settings['displacement_threshold_mm'])
    fd_thr = float(settings['fd_threshold_mm'])
    fd = table['fd'].to_numpy()[1:]
    covered = float(head_pos[-1, 0] - head_pos[0, 0]) if len(head_pos) > 1 else 0.0
    return {
        'description': (
            'Head motion from continuous head localization (' + source + '). Displacement: '
            'distance of the head origin (between the ears) from its position at the '
            'start. FD: framewise displacement between consecutive seconds, as MRIQC '
            f'computes it (rotations on a sphere of {settings["fd_radius_mm"]:g} mm).'),
        'source': source,
        'n_positions': int(len(head_pos)),
        'coverage_percent': round(100.0 * min(covered / duration_s, 1.0), 1) if duration_s > 0 else 0.0,
        'max_displacement_mm': round(float(table['displacement'].max()), 3),
        'mean_displacement_mm': round(float(table['displacement'].mean()), 3),
        'max_rotation_deg': round(float(table['rotation'].max()), 3),
        'fd_mean_mm': round(float(np.mean(fd)), 4) if fd.size else 0.0,
        'fd_max_mm': round(float(np.max(fd)), 4) if fd.size else 0.0,
        'fd_threshold_mm': fd_thr,
        'fd_num': int(np.sum(fd > fd_thr)),
        'fd_percent': round(100.0 * float(np.mean(fd > fd_thr)), 2) if fd.size else 0.0,
        'displacement_threshold_mm': disp_thr,
        'percent_time_above_displacement': round(100.0 * float(np.mean(table['displacement'] > disp_thr)), 2),
        'median_gof': round(float(np.median(head_pos[:, 7])), 4),
        'median_fit_error_mm': round(1000.0 * float(np.median(head_pos[:, 8])), 3),
        'mean_head_position_mm': [round(float(table[c].mean()), 2)
                                  for c in ('origin_x', 'origin_y', 'origin_z')],
        'unit_displacement': 'mm',
        'unit_rotation': 'degrees',
    }


def head_pos_to_csv(file_name_prefix: str, head_pos: np.ndarray) -> List[QC_derivative]:
    """MNE's head positions as a table (``t, q1, q2, q3, x, y, z, gof, err, v``)."""
    names = ['t', 'q1', 'q2', 'q3', 'x', 'y', 'z', 'gof', 'err', 'v']
    return [QC_derivative(content=pd.DataFrame(data=head_pos, columns=names),
                          name=file_name_prefix, content_type='df')]


def HEAD_movement_meg_qc(data_path: str, head_settings: Optional[dict] = None):
    """Head motion of one recording.

    Returns ``(derivatives, simple metric, report text, head positions as a
    table or None, head positions or None)``. When there are no positions the
    derivatives are empty and the text says why."""
    settings = dict(DEFAULTS)
    settings.update({k: v for k, v in (head_settings or {}).items() if v is not None})
    raw, _shielding, meg_system, _modality = load_data(data_path, preload=False)
    duration = float(raw.times[-1]) if raw.n_times else 0.0

    def log(message):
        print(f'___MEGqc___: {message}')

    t0 = time.time()
    try:
        head_pos, source = head_positions(raw, settings, log)
    except HeadPositionUnavailable as exc:
        head_str = f'Head positions not estimated. {exc}'
        log(head_str)
        return [], {'description': head_str, 'skipped': True, 'reason': str(exc)}, head_str, None, None
    log(f'Head position: {len(head_pos)} positions ({source}) in {format_duration(time.time() - t0)}.')
    # MNE times the fits on the acquisition's clock (a MEGIN recording's first
    # sample is often tens of seconds in); the report counts from its start.
    head_pos = head_pos.copy()
    head_pos[:, 0] -= float(raw.first_time)

    table = motion_table(head_pos, fd_radius_mm=float(settings['fd_radius_mm']))
    metrics = motion_metrics(table, head_pos, settings=settings, source=source, duration_s=duration)
    head_str = (
        f'Head positions from {source}: {metrics["n_positions"]} estimates covering '
        f'{metrics["coverage_percent"]:g} % of the recording. Largest displacement from the start '
        f'{metrics["max_displacement_mm"]:.2f} mm, largest rotation {metrics["max_rotation_deg"]:.2f} '
        f'degrees; mean framewise displacement {metrics["fd_mean_mm"]:.3f} mm per second, '
        f'{metrics["fd_num"]} second(s) above {metrics["fd_threshold_mm"]:g} mm.')
    log(head_str)
    # The thresholds and the source, once (first row), for the report's lines.
    for key, value in (('displacement_threshold_mm', float(settings['displacement_threshold_mm'])),
                       ('fd_threshold_mm', float(settings['fd_threshold_mm'])),
                       ('fd_radius_mm', float(settings['fd_radius_mm'])),
                       ('source', source)):
        table[key] = [value] + [None] * (len(table) - 1)
    derivs = head_pos_to_csv('Head', head_pos)
    derivs.append(QC_derivative(content=table, name='HeadMotion', content_type='df'))
    df_head_pos = derivs[0].content
    return derivs, metrics, head_str, df_head_pos, head_pos
