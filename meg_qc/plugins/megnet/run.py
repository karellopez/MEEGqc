"""Running MEGnet on one recording: ICA, classification, reference signals.

What MEEGqc does around megnet-neuro, and why:

* **The input is prepared here, in pieces.** megnet-neuro's ``main`` reads a
  file itself, whole and at the recorded sampling rate, beside the copy
  MEEGqc already holds: about 11 GB for a 47-minute CTF recording at 1200 Hz,
  twice over. MEEGqc reads the recording a minute at a time, keeps the MEG
  channels (CTF: with third-order gradient compensation, as megnet-neuro
  applies), resamples each minute to 250 Hz and hands megnet-neuro the
  result, about a fifth of the size. The line-noise notch and the 1-100 Hz
  band-pass megnet-neuro applies then run at 250 Hz.
* **The windows are combined here.** MEGnet classifies 60 s windows that
  overlap by 15 s and weights each window by how much of the recording only
  it covers. megnet-neuro 0.3.6 never uses the window that starts at 0 s, adds
  an end window computed from the number of components instead of samples
  (then drops it), and weights the windows with a Python loop over every
  sample (43 million steps for a 47-minute recording). The model and its
  input scaling are megnet-neuro's; the windows and their weights are done
  here as MEGnet describes them.
* **Components keep their sign.** An ICA component's sign is arbitrary; the
  ECG and EOG metrics find heartbeats and blinks in either direction.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import os
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np

from meg_qc.plugins.api import ReferenceResult, ReferenceSignal

#: What MEGnet's four outputs mean (megnet-neuro's label table: N, B, C, S).
CLASS_NAMES = ("brain or other", "blink", "cardiac", "saccade")
BRAIN, BLINK, CARDIAC, SACCADE = range(4)

#: MEGnet works on 250 Hz data in 60 s windows that overlap by 15 s.
TARGET_SFREQ = 250.0
WINDOW = 15000
OVERLAP = 3750

#: Marks a recording prepared here, so the notch/resample megnet-neuro would
#: apply to a file are not applied a second time.
_PREPARED = "MEEGqc: prepared for MEGnet (MEG channels, 250 Hz)"

_PATCHED = False
_CPU_SET = False


# ── which components ──────────────────────────────────────────────────────

def pick_components(classes: np.ndarray, probs: np.ndarray, class_id: int,
                    params: dict) -> Tuple[np.ndarray, np.ndarray]:
    """Components MEGnet put in ``class_id``, most probable first.

    One component unless ``combine_components``: then up to
    ``max_components_per_class`` whose probability for the class reaches
    ``probability_threshold`` (the most probable is always used)."""
    idx = np.where(np.asarray(classes) == class_id)[0]
    if idx.size == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    cls_probs = np.asarray(probs)[idx, class_id]
    order = np.argsort(cls_probs)[::-1]
    idx, cls_probs = idx[order], cls_probs[order]
    if not params.get("combine_components", False):
        return idx[:1], cls_probs[:1]
    keep = cls_probs >= float(params.get("probability_threshold", 0.9))
    keep[0] = True
    n = max(1, int(params.get("max_components_per_class", 1)))
    return idx[keep][:n], cls_probs[keep][:n]


def compose_signal(ica_ts: np.ndarray, comp_idx: np.ndarray, comp_probs: np.ndarray) -> np.ndarray:
    """One reference from one or more components.

    Several components are scaled to unit variance, turned to the sign of the
    most probable one (their correlation with it) and averaged with their
    probabilities as weights: added as they come, two components carrying
    the same heartbeat with opposite signs would cancel."""
    comp_idx = np.asarray(comp_idx, dtype=int)
    if comp_idx.size == 0:
        return np.array([])
    selected = np.atleast_2d(np.asarray(ica_ts, dtype=float)[comp_idx])
    if selected.shape[0] == 1:
        return selected[0]
    std = selected.std(axis=1, keepdims=True)
    std[std == 0] = 1.0
    z = (selected - selected.mean(axis=1, keepdims=True)) / std
    for i in range(1, z.shape[0]):
        if np.dot(z[0], z[i]) < 0:
            z[i] = -z[i]
    w = np.asarray(comp_probs, dtype=float)
    if w.size != z.shape[0] or np.sum(w) <= 0:
        w = np.ones(z.shape[0], dtype=float)
    return np.sum(z * (w / np.sum(w))[:, None], axis=0)


# ── the input ─────────────────────────────────────────────────────────────

def _ratio(sfreq: float) -> Tuple[int, int]:
    """``up``/``down`` taking ``sfreq`` to (very nearly) 250 Hz."""
    frac = Fraction(TARGET_SFREQ / float(sfreq)).limit_denominator(1000)
    return frac.numerator, frac.denominator


def prepare_input(raw, *, chunk_seconds: float = 60.0, log=print):
    """The MEG channels of ``raw`` at 250 Hz, read a piece at a time.

    ``raw`` may be read lazily (``preload=False``) and is not changed. For CTF
    recordings the third-order gradient compensation is applied first, as
    megnet-neuro does when it reads a ``.ds``. Bad channels stay in, marked
    bad: megnet-neuro leaves them out itself.
    """
    import mne
    from scipy.signal import firwin, resample_poly

    raw = raw.copy()
    if raw.info.get("comps") and raw.compensation_grade not in (None, 3):
        raw.apply_gradient_compensation(3)
    picks = mne.pick_types(raw.info, meg=True, ref_meg=False, exclude=[])
    sfreq = float(raw.info["sfreq"])
    up, down = _ratio(sfreq)
    out_sfreq = sfreq * up / down
    n = raw.n_times
    n_out = math.ceil(n * up / down)
    data = np.empty((len(picks), n_out), dtype=float)
    if up == down:
        step = max(1, int(round(chunk_seconds * sfreq)))
        for a in range(0, n, step):
            b = min(n, a + step)
            data[:, a:b] = raw.get_data(picks=picks, start=a, stop=b)
    else:
        # scipy's polyphase filter: its half-length in input samples sets
        # the padding each piece needs for its kept part to equal the
        # whole-recording result.
        half = 10 * max(up, down)
        window = firwin(2 * half + 1, 1.0 / max(up, down), window=("kaiser", 5.0))
        pad = math.ceil((half / up + 1) / down) * down
        step = max(1, int(round(chunk_seconds * sfreq / down))) * down
        for a in range(0, n, step):
            b = min(n, a + step)
            pa, pb = max(0, a - pad), min(n, b + pad)
            y = resample_poly(raw.get_data(picks=picks, start=pa, stop=pb), up, down,
                              axis=-1, window=window, padtype="line")
            o0 = a * up // down
            o1 = n_out if b == n else b * up // down
            off = (a - pa) * up // down
            data[:, o0:o1] = y[:, off:off + (o1 - o0)]
    info = mne.pick_info(raw.info, picks, verbose=False)
    with info._unlock():
        info["sfreq"] = out_sfreq
        if info["lowpass"] is None or info["lowpass"] > out_sfreq / 2:
            info["lowpass"] = out_sfreq / 2
        info["description"] = _PREPARED
    log(f"___MEGqc___: MEGnet input: {len(picks)} MEG channels, {n / sfreq:.0f} s "
        f"resampled from {sfreq:g} Hz to {out_sfreq:g} Hz.")
    return mne.io.RawArray(data, info, verbose=False)


def _patch_preprocess() -> None:
    """megnet-neuro's ``raw_preprocess``, made to fit what MEEGqc gives it.

    For a recording prepared by :func:`prepare_input` (already 250 Hz) only the
    notch and the 1-100 Hz band-pass remain. Otherwise as megnet-neuro does
    it, except that notch frequencies at or above the Nyquist frequency are
    left out: megnet-neuro asks for 50/100/150 Hz before resampling, and MNE
    refuses 150 Hz on data sampled at 300 Hz or less.
    """
    global _PATCHED
    if _PATCHED:
        return
    from MEGnet.prep_inputs import ICA as megnet_ica

    def raw_preprocess(raw, mains_freq=None):
        mains = float(mains_freq) if mains_freq else 50.0
        notch = np.arange(mains, TARGET_SFREQ * 2 / 3, mains)
        notch = notch[notch < float(raw.info["sfreq"]) / 2.0]
        if notch.size:
            raw.notch_filter(notch, verbose="ERROR")
        if raw.info.get("description") != _PREPARED:
            raw.resample(TARGET_SFREQ, verbose="ERROR")
        raw.filter(1.0, 100.0, verbose="ERROR")
        return raw

    megnet_ica.raw_preprocess = raw_preprocess
    _PATCHED = True


def _prefer_cpu() -> None:
    """Run MEGnet on the CPU unless ``MEGQC_MEGNET_GPU=1``.

    MEEGqc often runs many recordings in parallel, and each worker that touches
    the GPU reserves memory for a model of about 29 MB: a 28-way run gave 44
    "CUDA error: out of memory" failures. CPU inference of this model is cheap.
    """
    global _CPU_SET
    if _CPU_SET:
        return
    if os.environ.get("MEGQC_MEGNET_GPU", "").strip() in ("", "0", "false", "False"):
        os.environ.setdefault("KERAS_BACKEND", "torch")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _CPU_SET = True


def _model_path() -> str:
    import MEGnet
    return os.path.join(MEGnet.__path__[0], "model_v2k3", "model_v2.keras")


def _ensure_weights() -> Optional[str]:
    """``pip install megnet-neuro`` ships no model weights: they come from
    HuggingFace through ``megnet_init``. Fetch them before the ICA, which fails
    first without them. Returns the reason when they are still missing."""
    if os.path.exists(_model_path()):
        return None
    from MEGnet.megnet_init import main as megnet_init
    print("___MEGqc___: MEGnet model weights missing - downloading from HuggingFace...")
    os.environ.setdefault("KERAS_BACKEND", "torch")
    megnet_init()
    if not os.path.exists(_model_path()):
        return "MEGnet model weights unavailable after megnet_init; run `megnet_init` to download them"
    return None


_MODEL = None


def _load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    os.environ["KERAS_BACKEND"] = "torch"
    import keras

    original = keras.src.ops.operation.Operation.from_config

    # The saved model carries keyword arguments that newer Keras versions
    # reject; keep only the ones each layer's constructor accepts.
    @classmethod
    def lenient_from_config(cls, config):
        if isinstance(config, dict):
            try:
                valid = set(inspect.signature(cls.__init__).parameters) - {"self"}
                cleaned = {k: v for k, v in config.items()
                           if k in valid or k in ("name", "dtype", "trainable")}
                return original.__func__(cls, cleaned)
            except Exception:
                pass
        return original.__func__(cls, config)

    keras.src.ops.operation.Operation.from_config = lenient_from_config
    try:
        _MODEL = keras.models.load_model(_model_path())
    finally:
        keras.src.ops.operation.Operation.from_config = original
    return _MODEL


# ── classification ────────────────────────────────────────────────────────

def vote_windows(n_samples: int) -> Tuple[List[int], np.ndarray]:
    """Start of each 60 s window and its weight.

    Windows start every 45 s from 0 and one more ends at the last sample. A
    window's weight is the share of the recording it stands for: each sample
    counts 1 / (number of windows holding it). Shorter than one window: one
    window, the whole recording."""
    if n_samples <= WINDOW:
        return [0], np.ones(1)
    starts = list(range(0, n_samples - WINDOW + 1, WINDOW - OVERLAP))
    if starts[-1] + WINDOW < n_samples:
        starts.append(n_samples - WINDOW)
    cover = np.zeros(n_samples)
    for s in starts:
        cover[s:s + WINDOW] += 1.0
    weights = np.array([np.sum(1.0 / cover[s:s + WINDOW]) for s in starts])
    return starts, weights / weights.sum()


def classify(model, ica_ts: np.ndarray, maps: np.ndarray) -> np.ndarray:
    """Probability of each class for each component, ``(n_components, 4)``.

    Every window is scaled as megnet-neuro scales it (mean removed, range 8)
    and classified; the windows' outputs are averaged with their weights."""
    ica_ts = np.asarray(ica_ts, dtype=float)
    starts, weights = vote_windows(ica_ts.shape[1])
    total = None
    for start, weight in zip(starts, weights):
        win = ica_ts[:, start:start + WINDOW]
        if win.shape[1] < WINDOW:   # shorter than one window: MEGnet needs 60 s
            win = np.pad(win, ((0, 0), (0, WINDOW - win.shape[1])), mode="edge")
        span = win.max(axis=1, keepdims=True) - win.min(axis=1, keepdims=True)
        span[span == 0] = 1.0
        win = (win - win.mean(axis=1, keepdims=True)) * (8.0 / span)
        pred = np.asarray(model.predict([maps, win], verbose=0), dtype=float)
        total = pred * weight if total is None else total + pred * weight
    sums = total.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    return total / sums


def _read_components(run_dir: str) -> Tuple[np.ndarray, np.ndarray]:
    """The components' time courses and topographic images megnet-neuro wrote."""
    from scipy.io import loadmat

    names = []
    for i in range(1, 51):
        path = os.path.join(run_dir, f"component{i}.mat")
        if not os.path.isfile(path):
            break
        names.append(path)
    if not names:
        raise FileNotFoundError(f"MEGnet wrote no component*.mat files in {run_dir}")
    ica_ts = loadmat(os.path.join(run_dir, "ICATimeSeries.mat"))["arrICATimeSeries"].T
    maps = np.stack([loadmat(path)["array"] for path in names])
    n = min(ica_ts.shape[0], maps.shape[0])
    return ica_ts[:n], maps[:n]


def _component_table(probs: np.ndarray, used: Dict[int, str]) -> List[dict]:
    rows = []
    for i, p in enumerate(probs):
        rows.append({
            "component": i,
            "class": CLASS_NAMES[int(np.argmax(p))],
            **{f"p_{name.split()[0]}": round(float(p[k]), 4) for k, name in enumerate(CLASS_NAMES)},
            "used_for": used.get(i, ""),
        })
    return rows


def compute(raw, params: dict, *, data_path: str, work_dir: str) -> ReferenceResult:
    """MEGnet's ECG and EOG references for one recording.

    ``raw`` is the recording as recorded, read lazily; ``data_path`` is not
    needed (the input is prepared from ``raw``)."""
    try:
        from MEGnet.prep_inputs.ICA import main as run_ica_pipeline
    except Exception as exc:
        return ReferenceResult("failed", f"MEGnet could not be imported (package megnet-neuro): {exc}")

    missing = _ensure_weights()
    if missing:
        return ReferenceResult("failed", missing)
    _patch_preprocess()
    _prefer_cpu()

    line_freq = float(raw.info.get("line_freq") or 50.0)
    outbasename = f"megqc_{hashlib.sha1(str(data_path).encode('utf-8')).hexdigest()[:12]}"
    prepared = prepare_input(raw)
    sfreq = float(prepared.info["sfreq"])
    try:
        run_ica_pipeline(
            prepared,
            outbasename=outbasename,
            mains_freq=line_freq,
            save_preproc=False,
            save_ica=True,
            seedval=0,
            results_dir=work_dir,
            filename_raw=None,
            do_assess_bads=False,
            bad_channels=[],
        )
    finally:
        # megnet-neuro draws each component's map in a pyplot figure and
        # never closes it: 20 per recording, kept for the life of a worker.
        import matplotlib.pyplot as plt
        plt.close('all')
    del prepared
    ica_ts, maps = _read_components(os.path.join(work_dir, outbasename))
    probs = classify(_load_model(), ica_ts, maps)
    classes = probs.argmax(axis=1)

    ecg_idx, ecg_p = pick_components(classes, probs, CARDIAC, params)
    eog_idx, eog_p = pick_components(classes, probs, BLINK, params)
    eog_kind = "blink"
    if eog_idx.size == 0:
        eog_idx, eog_p = pick_components(classes, probs, SACCADE, params)
        eog_kind = "saccade"

    def reference(idx, p, kind) -> Optional[ReferenceSignal]:
        sig = compose_signal(ica_ts, idx, p)
        if sig.size == 0:
            return None
        what = ", ".join(f"{i} ({kind}, p = {q:.2f})" for i, q in zip(idx.tolist(), p.tolist()))
        return ReferenceSignal(sig, idx.tolist(), [float(x) for x in p.tolist()],
                               description=f"ICA component {what}")

    used = {i: "ECG" for i in ecg_idx.tolist()}
    for i in eog_idx.tolist():
        used[i] = "ECG and EOG" if i in used else "EOG"
    found = {name: int(np.sum(classes == k)) for k, name in enumerate(CLASS_NAMES)}
    details = {
        "classes": list(CLASS_NAMES),
        "components": _component_table(probs, used),
        "found": found,
        "sfreq": sfreq,
        "eog_class": eog_kind if eog_idx.size else "",
    }
    reasons = []
    if ecg_idx.size == 0:
        reasons.append("no component was classified as cardiac")
    if eog_idx.size == 0:
        reasons.append("no component was classified as blink or saccade")
    summary = (f"{len(classes)} components: " + ", ".join(
        f"{v} {k}" for k, v in found.items() if v))
    return ReferenceResult(
        "ok",
        reason=("; ".join(reasons) + f" ({summary})") if reasons else summary,
        ecg=reference(ecg_idx, ecg_p, "cardiac"),
        eog=reference(eog_idx, eog_p, eog_kind),
        details=details,
    )
