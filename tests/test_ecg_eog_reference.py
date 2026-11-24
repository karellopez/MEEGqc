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
    assert ee._source_from_method(method) == source


# ── the QC report's provenance ────────────────────────────────────────────

def _reference_tsv(folder: Path, desc: str, source: str) -> None:
    pd.DataFrame({"ECG": [1.0, 2.0], "signal_source": [source, None]}).to_csv(
        folder / f"sub-01_task-rest_desc-{desc}_meg.tsv", sep="\t", index=False)


def test_qc_provenance_reads_the_primary_reference_not_a_plugins(tmp_path):
    from meg_qc.plotting.meg_qc_dataset_qc_plots import _attach_signal_provenance
    calc = tmp_path / "calculation" / "meg" / "sub-01"
    calc.mkdir(parents=True)
    _reference_tsv(calc, "ECGchannel", "recorded")
    _reference_tsv(calc, "ECGchannelmegnet", "megnet")   # a plugin's independent one
    out = _attach_signal_provenance(pd.DataFrame({"subject": ["sub-01"], "task": ["rest"]}),
                                    tmp_path)
    assert out.loc[0, "ecg_signal_source"] == "recorded"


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
    out, events, _ = ee._preprocess_synthetic_reference(sig, 'ECG', 250.0, {}, 40)
    assert _share_found(events, truth, 20) > 0.95
    assert len(events) < 1.1 * len(truth)
    # Turned so its beats point up, for the mean heartbeat and the plots.
    assert np.median(out[truth]) > np.median(out)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_blinks_are_found_in_a_component_of_either_sign_despite_a_jump(sign):
    sig, truth = _blink_component(sign=sign)
    out, events, _ = ee._preprocess_synthetic_reference(sig, 'EOG', 250.0, {}, 20)
    assert _share_found(events, truth, 60) > 0.95
    assert len(events) <= len(truth) + 2
    assert np.median(out[truth]) > np.median(out)


def test_a_component_without_blinks_gives_few_events():
    rng = np.random.default_rng(3)
    sig = rng.normal(size=250 * 180)
    _, events, _ = ee._preprocess_synthetic_reference(sig, 'EOG', 250.0, {}, 20)
    assert len(events) / 3.0 < 3      # per minute


def test_event_agreement_counts_both_ways():
    out = ee._event_agreement([100, 200, 300, 900], [101, 205, 600], 1000.0, 0.01)
    assert out == {'agreement_precision': 0.5, 'agreement_recall': round(2 / 3, 3),
                   'agreement_tolerance_ms': 10}
    assert ee._event_agreement([], [1, 2], 1000.0, 0.01) == {}


# ── how a plugin's reference is used: independent always, fallback if needed ─

class _Ref:
    def __init__(self, use, has_signal=True, reason=''):
        self.source, self.label, self.use = 'fake', 'Fake', {'ECG': use, 'EOG': use}
        self.lowpass_h_freq = {'ECG': 40.0, 'EOG': 20.0}
        self.status, self.reason = 'ok', reason
        self._has = has_signal

    def requested(self, kind):
        return self.use.get(kind, 'off') != 'off'

    def wants(self, kind, how):
        return self.use.get(kind, 'off') in (how, 'both')

    def signal(self, kind):
        return SimpleNamespace(signal=np.zeros(10), component_ids=[0], component_probs=[0.9],
                               description='component 0') if self._has else None


@pytest.fixture
def ecg_parts(monkeypatch):
    """ECG_meg_qc with its data and its main analysis replaced: records which
    plugin analyses run, and how."""
    calls = []
    monkeypatch.setattr(ee, 'load_data', lambda path: (None, '', 'Triux', 'meg'))

    def analyse(raw, kind, ref, *, as_main, compare_with=None, **kw):
        calls.append(('main' if as_main else 'own', ref.source, compare_with))
        return [SimpleNamespace(name=f'{kind}channel{"" if as_main else ref.source}')], \
            {'n_events': 5, 'events_rate_per_min': 60.0, 'mean_waveform_ok': True}, 'text', True
    monkeypatch.setattr(ee, '_analyse_plugin_reference', analyse)
    return calls


def _main(outcome):
    """A stand-in for _ecg_main: 'ok' (recorded ECG with events), 'failed'
    (it failed its checks) or 'missing' (no ECG at all)."""
    def fake(raw, params, internal, channels, lobes, chosen, references):
        events = (np.array([10, 20]), 'recorded ECG') if outcome == 'ok' else (np.array([], int), 'recorded ECG')
        fallback = next((r for r in references if r.signal('ECG') is not None and r.wants('ECG', 'fallback')), None)
        if outcome != 'ok' and fallback is not None:
            return [], {'description': 'stood in'}, 'stood in', [], fallback, events
        return [], {'description': outcome}, outcome, [], None, events
    return fake


@pytest.mark.parametrize("outcome", ["ok", "failed", "missing"])
def test_independent_runs_whatever_the_main_reference_did(ecg_parts, monkeypatch, outcome):
    monkeypatch.setattr(ee, '_ecg_main', _main(outcome))
    derivs, simple, text, _ = ee.ECG_meg_qc({}, {}, 'x.fif', {}, {}, ['mag'], references=[_Ref('independent')])
    assert [c[:2] for c in ecg_parts] == [('own', 'fake')]
    assert 'ECGchannelfake' in {d.name for d in derivs}
    assert simple['plugin_references']['fake']['n_events'] == 5


def test_independent_is_compared_with_the_recorded_reference_when_there_is_one(ecg_parts, monkeypatch):
    monkeypatch.setattr(ee, '_ecg_main', _main('ok'))
    ee.ECG_meg_qc({}, {}, 'x.fif', {}, {}, ['mag'], references=[_Ref('independent')])
    (_, _, compare_with), = ecg_parts
    assert compare_with[1] == 'recorded ECG' and list(compare_with[0]) == [10, 20]


@pytest.mark.parametrize("outcome, expected", [("ok", []), ("failed", [('own', 'fake')]),
                                                ("missing", [('own', 'fake')])])
def test_fallback_runs_only_when_the_main_reference_is_missing_or_fails(ecg_parts, monkeypatch, outcome, expected):
    """With ``fallback`` the plugin stands in (its files also under its own
    name), and nothing runs when the recorded reference is fine."""
    monkeypatch.setattr(ee, '_ecg_main', _main(outcome))
    ee.ECG_meg_qc({}, {}, 'x.fif', {}, {}, ['mag'], references=[_Ref('fallback')])
    assert [c[:2] for c in ecg_parts] == expected


def test_a_plugin_without_a_reference_says_why(ecg_parts, monkeypatch):
    monkeypatch.setattr(ee, '_ecg_main', _main('ok'))
    ref = _Ref('independent', has_signal=False, reason='no component was classified as cardiac')
    _, _, text, _ = ee.ECG_meg_qc({}, {}, 'x.fif', {}, {}, ['mag'], references=[ref])
    assert ecg_parts == []
    assert 'Fake gave no ECG reference: no component was classified as cardiac.' in text
