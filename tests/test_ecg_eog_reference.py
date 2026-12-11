"""ECG/EOG reference signals: ranking against any reference source and the QC
report's provenance.

Each test pins a defect found in the 2026-11 review:

* a plugin's reference (``correlation_<plugin>``, e.g. MEGnet's) was accepted
  by the ECG/EOG loops but rejected by the functions that write the simple
  metrics, so a run whose primary reference came from a plugin failed;
* the QC report matched ``desc-ECGchannel*`` and so also read a plugin's
  independent reference (``desc-ECGchannelmegnet``), showing the wrong source.

MEGnet's own settings and component choice are tested in its plugin
(tests/test_megnet_plugin_code.py).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from meg_qc.calculation.metrics import ECG_EOG_meg_qc as ee
from meg_qc.calculation.metrics import ECG_EOG_references as refs

def _ch(name, r, p=0.01):
    return SimpleNamespace(name=name, corr_coef=r, p_value=p, main_peak_magnitude=abs(r))


# ── ranking against a reference, whatever its source ──────────────────────

@pytest.mark.parametrize("method", ["correlation_recorded", "correlation_reconstructed",
                                    "correlation_megnet", "correlation_anyplugin"])
def test_every_correlation_reference_ranks_channels_by_strength(method):
    out = ee.make_dict_global_ECG_EOG([_ch("A", 0.2), _ch("B", -0.9)], method)
    assert list(out["details"]) == ["B", "A"]


def test_an_unknown_method_is_named_in_the_error():
    with pytest.raises(ValueError, match="nope"):
        ee.make_dict_global_ECG_EOG([_ch("A", 0.1)], "nope")


def test_simple_metric_with_a_plugin_reference_names_it():
    ranked = {"mag": [_ch("A", 0.5)], "grad": [], "eeg": []}
    metric = ee.make_simple_metric_ECG_EOG(
        ranked, ["mag", "grad"], "ecg", {"mag": "", "grad": "no grad", "eeg": ""},
        "correlation_megnet")
    assert "(megnet)" in str(metric)


@pytest.mark.parametrize("method, source", [
    ("correlation_recorded", "recorded"), ("mean_threshold", "recorded"),
    ("no_ecg", "recorded"), ("correlation_reconstructed", "mne_reconstructed"),
    ("reconstructed-bad", "mne_reconstructed"), ("correlation_megnet", "megnet"),
    ("correlation_anyplugin", "anyplugin")])
def test_the_source_of_each_method(method, source):
    assert refs._source_from_method(method) == source


# ── where the references came from ────────────────────────────────────────────

def _reference_tsv(folder: Path, desc: str, source: str) -> None:
    pd.DataFrame({"ECG": [1.0, 2.0], "signal_source": [source, None]}).to_csv(
        folder / f"sub-01_task-rest_desc-{desc}_meg.tsv", sep="\t", index=False)


def test_the_provenance_reads_the_primary_reference_not_a_plugins(tmp_path):
    """From the recording's Summary, which records both references: the dataset and multi-dataset reports count
    the recording's own (recorded) reference, and name the plugin's apart. The plugin's label ("MEGnet") comes from
    the installed plugin, which loads only with MEGnet's libraries (the extra ``megnet``).

    The recording has no EOG reference, so the multi-dataset provenance counts it in the column "No usable
    reference: not measured" (:data:`~meg_qc.report.multi_about.UNMEASURED`): a dataset's row there counts every one
    of its recordings, and its dataset report says why each had none."""
    from collections import Counter

    from meg_qc import summary_reading
    from meg_qc.plugins.registry import find
    from meg_qc.report.dataset_reading import dataset_data
    from meg_qc.report.multi_about import UNMEASURED, _sources
    if find("megnet") is None:
        pytest.skip("MEGnet's libraries (megnet-neuro) are not installed here")
    calc = tmp_path / "calculation" / "sub-01" / "meg"
    calc.mkdir(parents=True)
    _reference_tsv(calc, "ECGchannel", "recorded")
    _reference_tsv(calc, "ECGchannelmegnet", "megnet")   # a plugin's independent one
    # a metric table, so the recording has a channel type (a row of the dataset's recordings)
    pd.DataFrame({"Name": ["MEG0111", "MEG0121"], "Type": ["mag", "mag"], "Lobe": ["Left Frontal"] * 2,
                  "Lobe Color": ["#1f77b4"] * 2, "Sensor_location_0": [0.0, 0.02], "Sensor_location_1": [0.0, 0.02],
                  "Sensor_location_2": [0.05, 0.06], "STD all": [1e-12, 2e-12]}).to_csv(
        calc / "sub-01_task-rest_desc-STDs_meg.tsv", sep="\t", index=False)
    from meg_qc.outputs import Analysis
    analysis = Analysis(root=tmp_path, source=tmp_path, dataset=tmp_path)
    summary_reading.prepare(analysis, log=lambda line: None)
    (rec,) = dataset_data(analysis, summary_reading.calculation_inventory(analysis), "meg", "ds").recordings
    assert rec.text("ecg_signal_source") == "recorded"
    assert rec.text("eog_signal_source") == ""                # no EOG reference
    from meg_qc.plotting.reference_sources import describe_source, parse_plugin_references
    assert list(parse_plugin_references(rec.text("plugin_references"))) == ["megnet"]
    assert describe_source("megnet") == "MEGnet synthetic component"   # its label from the installed plugin
    assert _sources([rec], "ecg") == Counter({"recorded": 1})
    assert _sources([rec], "eog") == Counter({UNMEASURED: 1})


# ── timestamps ───────────────────────────────────────────────────────────

def test_progress_timestamps_keep_their_format():
    import re
    from meg_qc.calculation.meg_qc_pipeline import _utc_timestamp
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", _utc_timestamp())


# ── events of a plugin's reference (an ICA component) ─────────────────────

def _heartbeat_component(sfreq=250.0, seconds=180, rate=70, sign=-1.0, end_step=True, seed=0):
    """A cardiac ICA component: sharp beats (pointing ``sign``), noise, and,
    like a CTF recording's zero-padded end, a large step in its last 2 s."""
    rng = np.random.default_rng(seed)
    n = int(sfreq * seconds)
    t = np.arange(n) / sfreq
    beats = np.arange(1.0, seconds - 3, 60.0 / rate)
    sig = rng.normal(scale=0.3, size=n)
    for b in beats:
        sig += sign * 4.0 * np.exp(-0.5 * ((t - b) / 0.012) ** 2)
    if end_step:
        sig[-int(2 * sfreq):] += 300.0
    return sig, (beats * sfreq).astype(int)


def _blink_component(sfreq=250.0, seconds=180, every=6.0, sign=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int(sfreq * seconds)
    t = np.arange(n) / sfreq
    blinks = np.arange(3.0, seconds - 3, every) + rng.uniform(-1, 1, size=len(np.arange(3.0, seconds - 3, every)))
    sig = rng.normal(scale=0.2, size=n)
    for b in blinks:
        sig += sign * 3.0 * np.exp(-0.5 * ((t - b) / 0.08) ** 2)
    sig[-int(2 * sfreq):] += 200.0
    return sig, (blinks * sfreq).astype(int)


def _share_found(events, truth, tol):
    events = np.asarray(events)
    return float(np.mean([np.min(np.abs(events - x)) <= tol for x in truth])) if len(events) else 0.0


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_heartbeats_are_found_in_a_component_of_either_sign_despite_a_jump(sign):
    """The recorded channels' ``mean + k * std`` peaks found 2 of 384 beats in
    MOUS's MEGnet cardiac component, whose zero-padded end is one huge step."""
    sig, truth = _heartbeat_component(sign=sign)
    out, events, _ = refs._preprocess_synthetic_reference(sig, 'ECG', 250.0, {}, 40)
    assert _share_found(events, truth, 20) > 0.95
    assert len(events) < 1.1 * len(truth)
    # Turned so its beats point up, for the mean heartbeat and the plots.
    assert np.median(out[truth]) > np.median(out)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_blinks_are_found_in_a_component_of_either_sign_despite_a_jump(sign):
    sig, truth = _blink_component(sign=sign)
    out, events, _ = refs._preprocess_synthetic_reference(sig, 'EOG', 250.0, {}, 20)
    assert _share_found(events, truth, 60) > 0.95
    assert len(events) <= len(truth) + 2
    assert np.median(out[truth]) > np.median(out)


def test_a_component_without_blinks_gives_few_events():
    rng = np.random.default_rng(3)
    sig = rng.normal(size=250 * 180)
    _, events, _ = refs._preprocess_synthetic_reference(sig, 'EOG', 250.0, {}, 20)
    assert len(events) / 3.0 < 3      # per minute


def test_event_agreement_counts_both_ways():
    out = refs._event_agreement([100, 200, 300, 900], [101, 205, 600], 1000.0, 0.01)
    assert out == {'agreement_precision': 0.5, 'agreement_recall': round(2 / 3, 3),
                   'agreement_tolerance_ms': 10}
    assert refs._event_agreement([], [1, 2], 1000.0, 0.01) == {}


# ── how a plugin's reference is used: always, or only when needed ─────────

class _Ref:
    """A plugin reference: computed on ensure(), as SyntheticReference is."""

    def __init__(self, use, has_signal=True, reason=''):
        self.source, self.label, self.use = 'fake', 'Fake', {'ECG': use, 'EOG': use}
        self.lowpass_h_freq = {'ECG': 40.0, 'EOG': 20.0}
        self.status, self.reason = 'not run', reason
        self._has = has_signal
        self.computations = 0

    def requested(self, kind):
        return self.use.get(kind, 'off') != 'off'

    def stands_in(self, kind):
        return self.use.get(kind, 'off') in ('fallback', 'always')

    def beside(self, kind):
        return self.use.get(kind, 'off') == 'always'

    @property
    def computed(self):
        return self.status != 'not run'

    def ensure(self):
        if not self.computed:
            self.status = 'ok'
            self.computations += 1
        return self

    def signal(self, kind):
        if self.status != 'ok' or not self._has:
            return None
        return SimpleNamespace(signal=np.zeros(10), component_ids=[0], component_probs=[0.9],
                               description='component 0')


@pytest.fixture
def ecg_parts(monkeypatch):
    """ECG_meg_qc with its data and its main analysis replaced: records which
    plugin analyses run, and how."""
    calls = []
    monkeypatch.setattr(refs, 'load_data', lambda path: (None, '', 'Triux', 'meg'))

    def analyze(raw, kind, ref, *, as_main, compare_with=None, **kw):
        calls.append(('main' if as_main else 'own', ref.source, compare_with))
        return [SimpleNamespace(name=f'{kind}channel{"" if as_main else ref.source}')], \
            {'n_events': 5, 'events_rate_per_min': 60.0, 'mean_waveform_ok': True}, 'text', True
    monkeypatch.setattr(refs, '_analyze_plugin_reference', analyze)
    return calls


def _main(outcome):
    """A stand-in for _ecg_main: 'ok' (recorded ECG with events), 'failed'
    (it failed its checks) or 'missing' (no ECG at all)."""
    def fake(raw, params, internal, channels, lobes, chosen, references):
        events = (np.array([10, 20]), 'recorded ECG') if outcome == 'ok' else (np.array([], int), 'recorded ECG')
        stand_in = None if outcome == 'ok' else refs.stand_in_reference(references, 'ECG')
        if stand_in is not None:
            return [], {'description': 'stood in'}, 'stood in', [], stand_in, events
        return [], {'description': outcome}, outcome, [], None, events
    return fake


@pytest.mark.parametrize("outcome", ["ok", "failed", "missing"])
def test_always_runs_whatever_the_main_reference_did(ecg_parts, monkeypatch, outcome):
    monkeypatch.setattr(refs, '_ecg_main', _main(outcome))
    derivs, simple, text, _ = refs.ECG_meg_qc({}, {}, 'x.fif', {}, {}, ['mag'], references=[_Ref('always')])
    assert [c[:2] for c in ecg_parts] == [('own', 'fake')]
    assert 'ECGchannelfake' in {d.name for d in derivs}
    assert simple['plugin_references']['fake']['n_events'] == 5


def test_always_is_compared_with_the_recorded_reference_when_there_is_one(ecg_parts, monkeypatch):
    monkeypatch.setattr(refs, '_ecg_main', _main('ok'))
    refs.ECG_meg_qc({}, {}, 'x.fif', {}, {}, ['mag'], references=[_Ref('always')])
    (_, _, compare_with), = ecg_parts
    assert compare_with[1] == 'recorded ECG' and list(compare_with[0]) == [10, 20]


@pytest.mark.parametrize("outcome, expected, computed", [("ok", [], 0), ("failed", [('own', 'fake')], 1),
                                                          ("missing", [('own', 'fake')], 1)])
def test_fallback_runs_only_when_the_main_reference_is_missing_or_fails(
        ecg_parts, monkeypatch, outcome, expected, computed):
    """With ``fallback`` the plugin is computed and stands in (its files also
    under its own name) only when the recording's own reference is missing or
    fails; otherwise it never runs."""
    monkeypatch.setattr(refs, '_ecg_main', _main(outcome))
    ref = _Ref('fallback')
    _, _, text, _ = refs.ECG_meg_qc({}, {}, 'x.fif', {}, {}, ['mag'], references=[ref])
    assert [c[:2] for c in ecg_parts] == expected
    assert ref.computations == computed
    if outcome == 'ok':
        assert "Fake did not run: the recording's own ECG passed its checks (ecg = fallback)." in text


def test_a_plugin_without_a_reference_says_why(ecg_parts, monkeypatch):
    monkeypatch.setattr(refs, '_ecg_main', _main('ok'))
    ref = _Ref('always', has_signal=False, reason='no component was classified as cardiac')
    _, _, text, _ = refs.ECG_meg_qc({}, {}, 'x.fif', {}, {}, ['mag'], references=[ref])
    assert ecg_parts == []
    assert 'Fake gave no ECG reference: no component was classified as cardiac.' in text


# ── the ECG's priority: recorded, then a plugin, then MNE's reconstruction ─

def _no_recorded_ecg(monkeypatch, plugin_ok):
    """_ecg_main on a recording without an ECG channel: which of the plugin
    and the reconstruction ran, in order."""
    order = []
    monkeypatch.setattr(refs, 'get_ECG_data_choose_method',
                        lambda raw, params, reconstruct=True: ('needs_reconstruction', 'No ECG channel found. ', '',
                                                               np.array([]), np.array([]), []))

    def analyze(raw, kind, ref, *, as_main, compare_with=None, **kw):
        order.append('plugin')
        return [], {'description': 'plugin', 'n_events': 5, 'events_rate_per_min': 60.0,
                    'mean_waveform_ok': plugin_ok, 'reference_problems': []}, 'plugin', plugin_ok
    monkeypatch.setattr(refs, '_analyze_plugin_reference', analyze)

    def reconstructed(raw, params):
        order.append('reconstruction')
        return 'reconstructed-bad', 'The ECG is reconstructed from the magnetometers. ', 'ECG rec', \
            np.zeros(2000), np.array([100, 900]), ['reconstruction_failed_checks']
    monkeypatch.setattr(refs, '_reconstructed_ecg', reconstructed)
    raw = SimpleNamespace(info={'sfreq': 1000.0}, ch_names=[])
    internal = {'ecg_epoch_tmin': -0.04, 'ecg_epoch_tmax': 0.04}
    params = {'norm_lvl': 1, 'gaussian_sigma': 4, 'thresh_lvl_peakfinder': 5}
    out = refs._ecg_main(raw, params, internal, {}, {}, ['mag'], [_Ref('fallback')])
    return order, out


def test_a_plugin_comes_before_the_reconstruction(monkeypatch):
    order, out = _no_recorded_ecg(monkeypatch, plugin_ok=True)
    assert order == ['plugin']
    assert out[4].source == 'fake'          # it stood in
    assert 'No usable recorded ECG. Fake stands in for it (fallback).' in out[2]
    assert out[1]['reference_problems'] == []


def test_the_reconstruction_is_tried_when_the_plugin_fails(monkeypatch):
    order, out = _no_recorded_ecg(monkeypatch, plugin_ok=False)
    assert order == ['plugin', 'reconstruction']
    assert out[4] is None
    assert "Fake's heartbeats failed their checks too." in out[2]
    assert out[1]['reference_problems'] == ['plugin_failed_checks', 'reconstruction_failed_checks']
