"""ECG and EOG reference signals supplied by plugins (for example MEGnet).

The ECG and EOG metrics need a reference: a recorded ECG/EOG channel, or for
ECG one MNE reconstructs from the MEG sensors. A plugin can add another one
(see :mod:`meg_qc.plugins.api`). :func:`prepare_references` hands the metrics
one :class:`SyntheticReference` per plugin its settings ask for. A reference
is computed when a metric first needs it (:meth:`SyntheticReference.ensure`),
once for both metrics: with ``fallback`` that is only when a recording's own
reference is missing or fails its checks, with ``always`` for every
recording. A plugin that does not apply to the recording (MEGnet: a short or
an EEG recording) says why.
"""
from __future__ import annotations

import hashlib
import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from meg_qc.outputs import Analysis, path_for
from meg_qc.plugins import registry
from meg_qc.plugins.api import ReferenceResult, ReferenceSignal, reference_lowpass, reference_use

KINDS = ("ECG", "EOG")


@dataclass
class SyntheticReference:
    """One plugin's reference signals for one recording."""

    source: str                  # the plugin's name: desc-ECGchannel<source>
    label: str                   # shown in logs and reports
    use: Dict[str, str]          # {"ECG": "always", "EOG": "fallback"}
    lowpass_h_freq: Dict[str, float]
    status: str = "not run"      # "ok", "skipped", "failed", or "not run" (not needed yet)
    reason: str = ""
    signals: Dict[str, Optional[ReferenceSignal]] = field(default_factory=dict)
    details: dict = field(default_factory=dict)   # the provider's own account (components)
    started: float = 0.0         # when it was computed (epoch seconds)
    seconds: float = 0.0         # how long computing it took
    compute: Optional[Callable[["SyntheticReference"], None]] = field(default=None, repr=False, compare=False)

    def requested(self, kind: str) -> bool:
        return self.use.get(kind, "off") != "off"

    def stands_in(self, kind: str) -> bool:
        """It stands in when the recording's own reference is missing or fails."""
        return self.use.get(kind, "off") in ("fallback", "always")

    def beside(self, kind: str) -> bool:
        """It is analyzed for every recording, beside the recording's own."""
        return self.use.get(kind, "off") == "always"

    @property
    def computed(self) -> bool:
        return self.status != "not run"

    def ensure(self) -> "SyntheticReference":
        """Compute it now if it has not been (once, for both metrics)."""
        if not self.computed and self.compute is not None:
            self.started = time.time()
            clock = time.perf_counter()
            try:
                self.compute(self)
            finally:
                self.seconds = time.perf_counter() - clock
        return self

    def signal(self, kind: str) -> Optional[ReferenceSignal]:
        """The signal when it was computed and found; never computes."""
        return self.signals.get(kind) if self.status == "ok" else None

    def channel_name(self, kind: str) -> str:
        return f"{self.label}_{kind}"

    @property
    def method(self) -> str:
        return f"correlation_{self.source}"


def resample_to_length(signal, target_len: int) -> np.ndarray:
    """A 1-D signal stretched to ``target_len`` samples (linear interpolation)."""
    arr = np.asarray(signal, dtype=float).reshape(-1)
    if arr.size == 0 or target_len <= 0:
        return np.zeros(max(target_len, 0), dtype=float)
    if arr.size == target_len:
        return arr
    return np.interp(np.linspace(0.0, 1.0, target_len), np.linspace(0.0, 1.0, arr.size), arr)


def _fit(sig: Optional[ReferenceSignal], n_times: int) -> Optional[ReferenceSignal]:
    if sig is None or np.asarray(sig.signal).size == 0:
        return None
    return ReferenceSignal(resample_to_length(sig.signal, n_times),
                           list(sig.component_ids), list(sig.component_probs),
                           description=getattr(sig, "description", ""))


def recording_as_recorded(data_file, default_settings: dict, analysis: Analysis):
    """The recording for plugins: ``(raw, path_of)``, where ``path_of()``
    returns a file holding exactly ``raw``.

    The metrics' own copy is not it: for CTF recordings MEEGqc re-types the
    axial gradiometers from "mag" to "grad" for its metrics, which leaves them
    with no coil type, and a plugin such as MEGnet (which reads magnetometer
    channels) then finds none. So plugins get the file as recorded, with only
    the channels.tsv corrections, read lazily, and cropped exactly like the
    metrics' copy so both share one time axis. Without cropping the path is the
    original file; with it, a FIF in the run's temporary folder of
    ``analysis`` (the kind ``temp_plugin_recording``, removed with it),
    written only when a plugin asks for the path, i.e. after it has accepted
    the recording. ``[GENERAL] apply_projectors``: the file's unapplied
    projectors applied, as every measure reads the data (the path is then
    such a copy too).
    """
    from meg_qc.calculation.loading import _apply_bids_channel_types, load_data

    raw, _, _, _ = load_data(str(data_file), preload=False)
    raw, _ = _apply_bids_channel_types(raw, str(data_file))
    projected = bool(default_settings.get("apply_projectors")) and any(not p["active"] for p in raw.info["projs"])
    if projected:
        raw.apply_proj(verbose=False)
    end = float(raw.times[-1])
    tmin = float(default_settings.get("crop_tmin") or 0.0)
    tmax = default_settings.get("crop_tmax")
    tmax = end if tmax is None or float(tmax) > end else float(tmax)
    if tmin <= 0 and tmax >= end and not projected:
        return raw, lambda: str(data_file)
    raw.crop(tmin=tmin, tmax=tmax)
    written: List[str] = []

    def path_of() -> str:
        if not written:
            tag = hashlib.sha1(str(data_file).encode("utf-8")).hexdigest()[:12]
            path = os.path.abspath(path_for(analysis, "temp_plugin_recording", hash=tag))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            raw.save(path, overwrite=True, verbose="ERROR")
            written.append(path)
        return written[0]

    return raw, path_of


def prepare_references(plugin_settings: Dict[str, dict], *, run_ecg: bool, run_eog: bool,
                       analysis: Analysis, load_recording) -> List[SyntheticReference]:
    """One :class:`SyntheticReference` for every reference plugin the
    settings ask for, not computed yet: each computes on its first
    :meth:`~SyntheticReference.ensure`.

    ``plugin_settings`` is ``all_qc_params["PLUGINS"]``; ``load_recording()``
    returns ``(raw, path_of)`` (see :func:`recording_as_recorded`) and is
    called at most once, by the first plugin computed. Nothing that goes
    wrong stops the recording: the plugin's reference is then "failed", with
    the reason, and the metrics run without it. A plugin's working folder is
    in the run's temporary folder of ``analysis`` (the kind
    ``temp_plugin_cache``).
    """
    refs: List[SyntheticReference] = []
    recording = {}                # "data": (raw, path_of) once loaded; "error": why not

    def _recording():
        if "data" not in recording and "error" not in recording:
            try:
                recording["data"] = load_recording()
            except Exception as exc:
                recording["error"] = f"the recording could not be read for plugins ({type(exc).__name__}: {exc})"
        return recording.get("data"), recording.get("error", "")

    for plugin in registry.reference_providers():
        cfg = plugin_settings.get(plugin.name)
        if cfg is None:
            continue
        section, params = cfg["section"], cfg["params"]
        use = {"ECG": reference_use(section, "ecg") if run_ecg else "off",
               "EOG": reference_use(section, "eog") if run_eog else "off"}
        if all(u == "off" for u in use.values()):
            print(f"___MEGqc___: {plugin.label} not requested by its settings "
                  f"[{plugin.settings_section}] - skipping.")
            continue
        refs.append(SyntheticReference(
            source=plugin.name, label=plugin.label, use=use,
            lowpass_h_freq={k: reference_lowpass(section, k) for k in KINDS},
            compute=_computer(plugin, params, analysis, _recording)))
    return refs


def _why_not_applied(provider, raw, params) -> str:
    """Why a plugin's reference does not apply to the recording (its own
    words); a failure to tell is a reason too. ``""`` when it applies."""
    try:
        return provider.applies_to(raw, params)
    except Exception as exc:
        return f"could not check the recording ({type(exc).__name__}: {exc})"


def _provider_result(plugin, provider, params, analysis, raw, path_of) -> ReferenceResult:
    """A plugin's reference computed in its cache folder: its result; a
    failure, or anything not a ReferenceResult, as a failed one."""
    try:
        work_dir = os.path.abspath(path_for(analysis, "temp_plugin_cache", plugin=plugin.name))
        os.makedirs(work_dir, exist_ok=True)
        result = provider.compute(raw, params, data_path=str(path_of()), work_dir=work_dir)
    except Exception as exc:
        traceback.print_exc()
        result = ReferenceResult("failed", f"{plugin.label} failed: {type(exc).__name__}: {exc}")
    if not isinstance(result, ReferenceResult):
        result = ReferenceResult("failed", f"{plugin.label} returned {type(result).__name__}, "
                                           "not a ReferenceResult")
    return result


def _take_result(ref: SyntheticReference, plugin, result: ReferenceResult, n_times: int) -> None:
    """A plugin's result into its reference: status, reason, details and
    signals (stretched to the recording's length), said."""
    ref.status, ref.reason = result.status, result.reason
    ref.details = dict(getattr(result, "details", None) or {})
    ref.signals = {"ECG": _fit(result.ecg, n_times), "EOG": _fit(result.eog, n_times)}
    found = [k for k in KINDS if ref.signals.get(k) is not None]
    detail = (f"; {' and '.join(found) or 'no'} reference found" if result.status == "ok" else "")
    print(f"___MEGqc___: {plugin.label}: {result.status}{detail}"
          + (f" - {result.reason}" if result.reason else ""))


def _computer(plugin, params, analysis, recording):
    """How one plugin's reference is computed, when it is needed."""

    def compute(ref: SyntheticReference) -> None:
        data, load_error = recording()
        if load_error:
            ref.status, ref.reason = "failed", load_error
            print(f"___MEGqc___: {plugin.label} failed - {load_error}")
            return
        raw, path_of = data
        provider = plugin.reference_provider
        why_not = _why_not_applied(provider, raw, params)
        if why_not:
            ref.status, ref.reason = "skipped", why_not
            print(f"___MEGqc___: {plugin.label} skipped - {why_not}")
            return
        print(f"___MEGqc___: Computing {plugin.label} reference signals...")
        _take_result(ref, plugin, _provider_result(plugin, provider, params, analysis, raw, path_of), raw.n_times)

    return compute


def component_tables(refs: List[SyntheticReference]):
    """``(source, DataFrame)`` for each plugin that reported its components
    (MEGnet: every ICA component, its class probabilities and what it was
    used for), written as ``desc-ECGcomponents<source>`` (``EOG...`` when only
    the EOG metric runs)."""
    import pandas as pd

    out = []
    for ref in refs:
        rows = (ref.details or {}).get("components")
        if ref.status == "ok" and rows:
            df = pd.DataFrame(rows)
            df.insert(0, "source", ref.source)
            df.insert(1, "source_label", ref.label)
            out.append((ref.source, df))
    return out
