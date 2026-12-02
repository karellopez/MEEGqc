"""M3.2a: every figure of the subject report carries its explanation.

A synthetic analysis folder holds, for one MEG recording with magnetometers,
gradiometers and EEG channels (and one EEG recording), a file of every kind
the subject report draws, in the form the calculation writes it (the channel
tables, the PSD noise and band tables, the ECG and EOG references, a plugin's
reference and components, muscle, head motion and head positions, the
stimulus channels and the event summary). The subject report is built from it
as the command builds it (``process_subject``), and every figure block of the
page is read: each holds one "How to read this" line naming an explanation
the module holds, and every subject-level explanation is named by a figure of
the page (so none is without a figure). Figure kinds no fixture reaches are
built here all the same (the plugin's components, head motion, a stimulus
channel drawn as a line), so the list of ids not reached is empty.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meg_qc.calculation.metrics.ECG_EOG_meg_qc import _build_reference_df
from meg_qc.outputs import analysis_for, scan
from meg_qc.plotting import explanations
from meg_qc.plotting import meg_qc_plots as plots
from meg_qc.plotting.figure_help import ELEMENT_CLASS, SUMMARY

#: The subject-level ids a fixture of the golden runs does not reach, with the
#: reason (step 3.2a's list of every figure on the subject pages of out_s31i):
#: none, every id is drawn by some fixture (the plugin's components by G2, head
#: motion and positions by G5's MOUS, the event counts by G2, G4 and G5).
NOT_REACHED_BY_A_FIXTURE: dict = {}

SFREQ = 250.0
N_EPOCHS = 6


def _positions(n: int, radius: float, z0: float, phase: float = 0.0):
    """``n`` points on a cap: a ring of directions at three heights."""
    out = []
    for i in range(n):
        theta = 2 * np.pi * i / n + phase
        tilt = 0.4 + 0.5 * ((i % 3) / 2)
        out.append((radius * np.cos(theta) * np.sin(tilt), radius * np.sin(theta) * np.sin(tilt),
                    z0 + radius * np.cos(tilt)))
    return out


LOBES = ("Left Frontal", "Right Frontal", "Left Occipital", "Right Occipital")
COLORS = dict(zip(LOBES, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")))


def _channels():
    """(name, type, lobe, position) of 8 magnetometers, 16 gradiometers (two
    at each magnetometer's position) and 8 EEG electrodes."""
    rows = []
    for i, pos in enumerate(_positions(8, 0.1, 0.0)):
        lobe = LOBES[i % 4]
        rows.append((f"MEG{i + 1:02d}11", "mag", lobe, pos))
        rows.append((f"MEG{i + 1:02d}12", "grad", lobe, pos))
        rows.append((f"MEG{i + 1:02d}13", "grad", lobe, pos))
    for i, pos in enumerate(_positions(8, 0.09, 0.0, phase=0.2)):
        rows.append((f"EEG{i + 1:03d}", "eeg", LOBES[i % 4], pos))
    return rows


def _channel_table(seed: int) -> pd.DataFrame:
    """A channel table with every column the subject report draws."""
    rng = np.random.default_rng(seed)
    rows = []
    t_artifact = np.round(np.arange(-0.08, 0.08 + 1e-9, 1 / SFREQ), 3)
    freqs = np.arange(1.0, 101.0, 1.0)
    for name, ch_type, lobe, pos in _channels():
        scale = {"mag": 1e-12, "grad": 1e-10, "eeg": 1e-5}[ch_type]
        row = {"Name": name, "Type": ch_type, "Lobe": lobe, "Lobe Color": COLORS[lobe], "System": "TRIUX",
               "Sensor_location_0": pos[0], "Sensor_location_1": pos[1], "Sensor_location_2": pos[2],
               "STD all": scale * rng.uniform(1, 2), "PtP all": 6 * scale * rng.uniform(1, 2)}
        row.update({f"STD epoch_{e}": scale * rng.uniform(1, 2) for e in range(N_EPOCHS)})
        row.update({f"PtP epoch_{e}": 6 * scale * rng.uniform(1, 2) for e in range(N_EPOCHS)})
        spectrum = scale / np.sqrt(freqs) * (1 + 3 * (np.abs(freqs - 50) < 0.5))
        row.update({f"PSD_Hz_{f:g}": v for f, v in zip(freqs, spectrum)})
        wave = scale * np.exp(-(t_artifact / 0.02) ** 2) * rng.uniform(0.2, 1)
        for kind in ("ecg", "eog"):
            row.update({f"mean_{kind}_sec_{t:g}": v for t, v in zip(t_artifact, wave)})
            row.update({f"smoothed_mean_{kind}_sec_{t:g}": v for t, v in zip(t_artifact, wave)})
            row.update({f"{kind}_corr_coeff": rng.uniform(-1, 1), f"{kind}_pval": 0.01,
                        f"{kind}_amplitude_ratio": rng.uniform(0.5, 2), f"{kind}_similarity_score": rng.uniform(0, 1)})
        rows.append(row)
    return pd.DataFrame(rows)


def _reference(name: str, source: str = "recorded", label: str = "") -> pd.DataFrame:
    n = int(20 * SFREQ)
    beats = np.arange(100, n - 100, int(0.9 * SFREQ))
    signal = np.zeros(n)
    signal[beats] = 1e-3
    t = np.linspace(-0.08, 0.08, 41)
    wave = 1e-3 * np.exp(-(t / 0.02) ** 2)
    return _build_reference_df(channel_name=name, signal=signal, event_indexes=beats, sfreq=SFREQ, mean_wave=wave,
                               mean_wave_time=t, source_label=source, mean_wave_shifted=np.roll(wave, 2),
                               source_name=label)


def _tables(ch: str) -> dict:
    """The PSD noise and band tables of one channel type."""
    noise = pd.DataFrame({f"noisy_freqs_{ch}": [50.0, 100.0], f"noise_ampl_{ch}": [2e-12, 1e-12],
                          f"noise_ampl_relative_to_signal_{ch}": [0.1, 0.05],
                          f"total_amplitude_{ch}": [2e-11, np.nan]})
    names = ["delta (0.5-4 Hz)", "theta (4-8 Hz)", "alpha (8-12 Hz)", "beta (12-30 Hz)", "gamma (30-100 Hz)"]
    waves = pd.DataFrame([[1e-12] * 5 + [1e-11], [0.1, 0.1, 0.2, 0.2, 0.3, 1.0]], columns=names + ["total_amplitude"],
                         index=[f"absolute_{ch}", f"relative_{ch}"])
    return {f"PSDnoise{ch.capitalize()}": noise.to_csv(sep="\t", index=False),
            f"PSDwaves{ch.capitalize()}": waves.to_csv(sep="\t")}


def _event_summary() -> dict:
    return {"event_summary": {"source": "find_events", "id_to_trial_type": {"1": "face", "2": "house"},
                              "count_before_merge": {"1": 10, "2": 8}, "count_after_merge": {"1": 9, "2": 8},
                              "total_before_merge": 18, "total_after_merge": 17, "dropped_count": 1,
                              "all_ids": [1, 2]},
            "stim_channel_event_counts": {"STI101": {"1": 10, "2": 8}, "STI301": {}},
            "bids_events_info": {"event_onsets_s": [1.0, 2.0, 3.5], "event_ids": [1, 2, 1],
                                 "id_to_trial_type": {"1": "face", "2": "house"}, "id_counts": {"1": 2, "2": 1},
                                 "total_events": 3}}


def _stimulus() -> str:
    n = int(20 * SFREQ)
    ids = np.zeros(n, dtype=int)
    ids[np.arange(200, n - 200, 400)] = 1
    ids[np.arange(400, n - 200, 400)] = 2
    return pd.DataFrame({"time": np.arange(n) / SFREQ, "STI101": ids,
                         "STI301": np.sin(np.arange(n) / 50.0)}).to_csv(sep="\t", index=False)


def _muscle() -> str:
    n = 500
    scores = np.sin(np.arange(n) / 20.0) * 6
    return pd.DataFrame({"data_times": np.arange(n) / 10.0, "scores_muscle": scores,
                         "high_scores_muscle_times": [3.0, 9.0] + [np.nan] * (n - 2),
                         "high_scores_muscle": [6.0, 5.5] + [np.nan] * (n - 2),
                         "ch_type": ["mag"] + [np.nan] * (n - 1)}).to_csv(sep="\t", index=False)


def _head_motion() -> str:
    n = 20
    df = pd.DataFrame({"t": np.arange(n, dtype=float), "x": np.linspace(0, 2, n), "y": 0.0, "z": 0.0,
                       "rot_x": 0.0, "rot_y": 0.0, "rot_z": np.linspace(0, 1, n), "displacement": np.linspace(0, 2, n),
                       "rotation": np.linspace(0, 1, n), "fd": np.full(n, 0.1),
                       "origin_x": 0.0, "origin_y": 0.0, "origin_z": 40.0})
    for key, value in (("displacement_threshold_mm", 5.0), ("fd_threshold_mm", 1.0), ("fd_radius_mm", 50.0),
                       ("source", "MEGIN continuous head localization")):
        df[key] = [value] + [None] * (n - 1)
    return df.to_csv(sep="\t", index=False)


def _head_positions() -> str:
    return pd.DataFrame({"t": [0.0, 1.0, 2.0], "q1": 0.0, "q2": 0.0, "q3": 0.0, "x": 0.0, "y": 0.0, "z": 0.04,
                         "gof": [0.99, 0.995, 0.999], "err": [0.001, 0.0005, 0.0007], "v": 0.0}).to_csv(sep="\t")


def _components() -> str:
    return pd.DataFrame({"source": "megnet", "source_label": "MEGnet", "component": [0, 1, 2],
                         "class": ["cardiac", "brain or other", "blink"],
                         "p_brain_or_other": [0.05, 0.9, 0.1], "p_blink": [0.0, 0.05, 0.85],
                         "p_saccade": [0.0, 0.05, 0.05], "p_cardiac": [0.95, 0.0, 0.0],
                         "used_for": ["ECG", "", "EOG"]}).to_csv(sep="\t", index=False)


def _write_recording(folder: Path, stem: str, modality: str, seed: int) -> None:
    import mne

    folder.mkdir(parents=True, exist_ok=True)

    def put(desc: str, text: str, ext: str = ".tsv") -> None:
        (folder / f"{stem}_desc-{desc}_{modality}{ext}").write_text(text)

    table = _channel_table(seed)
    if modality == "eeg":
        table = table[table["Type"] == "eeg"]
    for desc in ("STDs", "PtPsManual", "PSDs", "ECGs", "EOGs"):
        put(desc, table.to_csv(sep="\t"))
    for ch in (["eeg"] if modality == "eeg" else ["mag", "grad", "eeg"]):
        for desc, text in _tables(ch).items():
            put(desc, text)
    put("ECGchannel", _reference("ECG063").to_csv(sep="\t", index=False))
    put("EOGchannel", _reference("EOG061").to_csv(sep="\t", index=False))
    put("Muscle", _muscle())
    put("stimulus", _stimulus())
    put("EventSummary", json.dumps(_event_summary()), ".json")
    put("ReportStrings", json.dumps({"STD": "", "PSD": "", "ECG": "", "EOG": "", "MUSCLE": "", "HEAD": "",
                                     "STIMULUS": "", "INITIAL_INFO": ""}), ".json")
    put("SimpleMetrics", json.dumps({"STD": {"note": 1}}), ".json")
    mne.io.write_info(folder / f"{stem}_desc-RawInfo_{modality}.fif",
                      mne.create_info(["MEG0111"], SFREQ, "mag"))
    if modality == "meg":
        put("ECGchannelmegnet", _reference("MEGnet_ECG", "megnet", "MEGnet").to_csv(sep="\t", index=False))
        put("ECGsmegnet", table.to_csv(sep="\t"))
        put("ECGcomponentsmegnet", _components())
        put("HeadMotion", _head_motion())
        put("Head", _head_positions())


def _analysis(dataset: Path):
    (dataset / "sub-01").mkdir(parents=True)
    (dataset / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    root = dataset / "derivatives" / "MEEGqc" / "calculation" / "sub-01"
    _write_recording(root / "meg", "sub-01_task-rest", "meg", 0)
    _write_recording(root / "eeg", "sub-01_task-oddball", "eeg", 1)
    return analysis_for(dataset)


@pytest.fixture(scope="module")
def pages(tmp_path_factory):
    analysis = _analysis(tmp_path_factory.mktemp("explained") / "ds")
    inventory = scan(analysis)
    metrics = plots.report_metrics(inventory)
    inputs = plots.report_inputs(inventory, metrics)
    plots.process_subject(sub="01", derivs_to_plot=inputs["01"], metrics=metrics,
                          plot_settings={"m_or_g": ["mag", "grad", "eeg"]}, analysis=analysis, dataset_name="ds")
    found = sorted(Path(analysis.root, "reports").rglob("*subjectQaReport*.html"))
    return {path.parent.name: path.read_text(encoding="utf-8") for path in found}


_HELP = re.compile(r"<details class='figure-help' data-explanation='([^']+)'><summary>([^<]*)</summary></details>")


def _blocks(page: str):
    """(title, figure html, what follows the figure) of every figure block."""
    starts = [m.start() for m in re.finditer(r"<div class='figure-card'>", page)]
    out = []
    for start in starts:
        title = re.match(r"<div class='figure-card'><h4>([^<]*)</h4>", page[start:]).group(1)
        end = page.index("class='plot-controls'></div></div>", start) + len("class='plot-controls'></div></div>")
        tail_end = page.index("</div>", end)
        out.append((title, page[start:end], page[end:tail_end]))
    return out


def test_every_figure_of_the_subject_report_has_a_help_line_with_a_known_id(pages):
    assert set(pages) == {"meg", "eeg"}
    for modality, page in pages.items():
        blocks = _blocks(page)
        assert blocks and len(blocks) == page.count("class='js-lazy-plot'"), modality
        for title, _figure, after in blocks:
            helps = _HELP.findall(after)
            assert len(helps) == 1, (modality, title, after[:200])
            ident, summary = helps[0]
            assert summary == SUMMARY and ident in explanations.EXPLANATIONS, (modality, title, ident)
            assert "subject" in explanations.explanation(ident).levels


def test_every_subject_level_explanation_is_drawn_by_a_figure_of_a_subject_page(pages):
    drawn = {ident for page in pages.values() for ident in _HELP.findall(page) for ident in [ident[0]]}
    subject_ids = {e.id for e in explanations.EXPLANATIONS.values() if "subject" in e.levels}
    assert subject_ids - drawn == set(NOT_REACHED_BY_A_FIXTURE), sorted(subject_ids - drawn)
    assert drawn <= subject_ids


def test_a_page_holds_each_explanation_it_uses_once_with_its_four_parts(pages):
    for page in pages.values():
        (element,) = re.findall(rf"<script id='[^']+' class='{ELEMENT_CLASS}' type='application/json'>(.*?)</script>",
                                page, re.S)
        texts = json.loads(element.replace("<\\/", "</"))
        used = list(dict.fromkeys(m[0] for m in _HELP.findall(page)))
        assert list(texts) == used
        for ident, parts in texts.items():
            e = explanations.explanation(ident)
            assert parts == [[heading, getattr(e, field)] for field, heading in explanations.PARTS]


def test_the_figures_carry_no_explanation_as_a_note(pages):
    """The notes under the figures were explanations: they are the help lines
    now, and no figure of the subject report has a note of facts."""
    for page in pages.values():
        assert "class='figure-note'>" not in page.split("<style>")[-1].split("</style>")[-1]
