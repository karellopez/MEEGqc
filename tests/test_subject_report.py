"""The subject report (M3.3: meg_qc.report), built from a synthetic analysis
holding a file of every kind it draws (tests/fixtures/subject_analysis.py):
what it writes and where, its pages and switches, every figure explained, the
values it draws read back from the page and compared with the files they come
from, the QC marks tagged so the QC switch hides them, the parts a selection
builds, its two forms (one file, a folder of pages) and its detail options."""
from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from meg_qc.outputs import path_for, read, scan, select
from meg_qc.plotting.explanations import EXPLANATIONS
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report import parts as PARTS
from meg_qc.report.build import make_subject_reports, subject_reports
from meg_qc.report.figures.common import decoded
from meg_qc.systems import amplitude_scale_unit

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, FIXTURES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SA = _load("subject_analysis")
EP = _load("explained_pages")
REST1 = "sub-01_task-rest_run-1"


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """The analysis, the timing units the build returned, and both reports as their pages hold them."""
    dataset = tmp_path_factory.mktemp("subject") / "ds"
    analysis = SA.analysis(dataset)
    units = make_subject_reports(str(dataset))
    paths = {m: path_for(analysis, "subject_report", subject="01", modality=m) for m in ("meg", "eeg")}
    return analysis, units, paths, {m: EP.read_report(p) for m, p in paths.items()}


@pytest.fixture(scope="module")
def meg(made):
    return made[3]["meg"]


def _built(tmp_path, options: ReportOptions, modality: str = "meg"):
    """A report of a fresh analysis built with ``options``, as its pages hold it."""
    analysis = SA.analysis(tmp_path / "ds", gqi_attempts=1)
    subject_reports("01", analysis, "ds", options, [modality])
    path = path_for(analysis, "subject_report", subject="01", modality=modality)
    folder = path.with_suffix("")
    return analysis, EP.read_report(folder if options.split_output else path), path


# --------------------------------------------------------------------------- #
# What it writes, its pages and switches
# --------------------------------------------------------------------------- #
def test_one_report_per_subject_and_modality_at_its_name_of_decision_16(made):
    analysis, units, paths, _reports = made
    for modality, path in paths.items():
        assert path.name == f"sub-01_desc-subjectReport_{modality}.html" and path.is_file()
    inventory = scan(analysis)
    assert sorted(f.recording.modality if f.recording else f.param("modality") or ""
                  for f in select(inventory, "subject_report")) in (["eeg", "meg"], ["", ""])
    log = [f for f in select(inventory, "metric_log")]
    assert log, "the metric log beside the reports"
    entries = json.loads(log[0].path.read_text())
    assert entries["summary"]["errors"] == 0 and entries["summary"]["total"] == len(entries["metrics"]) > 0
    assert [u["name"] for u in units] == ["sub-01"]


def test_the_metric_logs_are_named_by_their_modality_and_replace_an_eeg_log_named_meg(tmp_path):
    """3.3c4's defect: the metric log of an EEG subject was named _meg in its eeg folder. It is named by its
    modality; one written before under the old name is read as that subject's EEG log, and a new build replaces it
    (two logs of one subject and modality would be two files of one kind for every reader)."""
    analysis = SA.analysis(tmp_path / "ds", gqi_attempts=0)
    today = path_for(analysis, "metric_log", subject="01", modality="eeg")
    assert today.name == "sub-01_desc-MetricLog_eeg.json"
    old = today.with_name("sub-01_desc-MetricLog_meg.json")
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({"subject": "01", "metrics": []}))
    (found,) = select(scan(analysis), "metric_log")
    assert (found.path, found.param("modality")) == (old, "eeg")
    subject_reports("01", analysis, "ds", ReportOptions(), ["meg", "eeg"])
    names = {kind: {(f.param("modality"), f.path.name) for f in select(scan(analysis), kind)}
             for kind in ("metric_log", "metric_log_text")}
    assert names["metric_log"] == {("meg", "sub-01_desc-MetricLog_meg.json"), ("eeg", "sub-01_desc-MetricLog_eeg.json")}
    assert names["metric_log_text"] == {("meg", "sub-01_desc-MetricLog_meg.txt"), ("eeg", "sub-01_desc-MetricLog_eeg.txt")}
    assert not old.exists() and json.loads(today.read_text())["metrics"]


def test_the_pages_are_in_the_menu_s_order_about_first(made):
    for report in made[3].values():
        assert report.pages == ["about", "overview", "findings", "std", "ptp", "drift", "psd", "ecg", "eog", "muscle",
                                "head", "events", "gqi"]
        page = next(iter(report.texts.values()))
        menu = page[page.index('<nav class="menu"'):page.index("</nav>", page.index('<nav class="menu"'))]
        assert menu.index("About this report") < menu.index("Overview") < menu.index("What to look at")
        depth = deepest = 0
        for tag in re.findall(r"</?ul\b", menu):
            depth += -1 if tag.startswith("</") else 1
            deepest = max(deepest, depth)
        assert deepest == 2, "two levels at most"
        assert "MEEGqc" in page and "data:image/png;base64," in page, "the logo and the name in the top bar"


def test_the_switches_hold_what_the_recordings_have(made):
    meg, eeg = made[3]["meg"].meta, made[3]["eeg"].meta
    by_id = {s["id"]: s for s in meg["switches"]}
    assert [o[0] for o in by_id["task"]["options"]] == ["rest", "smt"]
    assert [o[0] for o in by_id["run"]["options"]] == ["1", "2"]
    assert by_id["type"]["options"] == [["mag", "MAG"], ["grad", "GRAD"], ["both", "MAG and GRAD"]]
    assert [o[0] for o in by_id["attempt"]["options"]] == ["1", "2"] and meg["default_attempt"] == "2"
    eeg_types = {s["id"]: s for s in eeg["switches"]}["type"]["options"]
    assert eeg_types == [["eeg", "EEG"]], "MAG and GRAD only where both are"
    assert [r["key"] for r in meg["recordings"]] == [REST1, "sub-01_task-rest_run-2", "sub-01_task-smt"]
    assert meg["about"] == "sub-01 · ds (MEG, TRIUX)" and eeg["about"] == "sub-01 · ds (EEG)"


def test_every_figure_has_its_explanation_and_every_explanation_a_figure(made):
    _analysis, _units, paths, reports = made
    assert EP.assert_explained(paths.values()) > 300
    drawn = {c.help for r in reports.values() for c in r.cards if c.help}
    subject_level = {e.id for e in EXPLANATIONS.values() if "subject" in e.levels}
    assert drawn <= subject_level
    assert subject_level - drawn == set(), sorted(subject_level - drawn)


def test_every_part_of_the_subject_level_is_drawn_by_a_card(meg):
    built = {c.part for c in meg.cards}
    subject_parts = {p.id for p in PARTS.PARTS if p.level == "subject" and p.default}
    assert subject_parts - built == set(), sorted(subject_parts - built)


def test_no_text_is_cut_and_no_placeholder_label_is_shown(made):
    for report in made[3].values():
        for text in report.texts.values():
            visible = re.sub(r"<[^>]+>", " ", re.sub(r"<script\b.*?</script>|<style\b.*?</style>", "", text, flags=re.S))
            assert "…" not in visible and "..." not in visible.replace("[,SELECTOR...]", "")
            for word in ("TODO", "Lorem", "placeholder", "Coming soon", "Loading"):
                assert word not in visible, word
            assert "—" not in visible and "–" not in visible, "no em or en dash"


def test_every_page_is_ascii_and_holds_the_settings_as_the_calculation_saved_them(made):
    """Markup beyond ASCII as character references, JSON with its escapes (a page of hundreds of megabytes is
    held at one byte a character); the .ini a reader copies or downloads read back as the snapshot's text,
    quotes, ampersands and all."""
    analysis = made[0]
    (snapshot,) = select(scan(analysis), "used_settings")
    for report in made[3].values():
        for text in report.texts.values():
            assert text.isascii()
        page = next(iter(report.texts.values()))
        held = re.search(r'<script type="application/json" id="settings-ini">(.*?)</script>', page, re.S).group(1)
        assert json.loads(held.replace("<\\/", "</")) == snapshot.path.read_text(encoding="utf-8")
    assert "&#183;" in made[3]["meg"].texts[made[2]["meg"].name]


def test_the_page_names_no_path_of_this_machine(made, tmp_path_factory):
    analysis = made[0]
    for report in made[3].values():
        for text in report.texts.values():
            assert str(analysis.root) not in text and str(Path.home()) not in text


# --------------------------------------------------------------------------- #
# The values it draws, read back from the page
# --------------------------------------------------------------------------- #
def _key_spec(report, card_id: str, view: str = None, **attrs) -> dict:
    card = report.card(card_id)
    block = card.html
    for m in re.finditer(r'<div class="key"([^>]*)>(.*?)(?=<div class="key"|<details|<div class="resize-grip")', block,
                         re.S):
        got = dict(re.findall(r'data-([a-z]+)="([^"]*)"', m.group(1)))
        if all(got.get(k) == v for k, v in attrs.items()):
            cells = re.findall(r'data-v="([^"]+)"[^>]*>(.*?)(?=<div class="vplot|$)', m.group(2), re.S)
            for v, cell in cells:
                if view is None or v == view:
                    return report.resolved(re.search(r'data-spec="(\d+)"', cell).group(1))
    raise AssertionError(f"no figure of {card_id} for {attrs} {view}")


def _table(analysis, kind, rec, **params):
    (found,) = [f for f in select(scan(analysis), kind) if f.recording and f.recording.stem == rec
                and all(f.param(k) == v for k, v in params.items())]
    return read(found)


def test_the_channel_x_epoch_map_holds_every_value_and_every_flag_of_the_tables(made, meg):
    analysis = made[0]
    table = _table(analysis, "std_per_channel", REST1)
    mags = table[table["Type"] == "mag"]
    factor, unit = amplitude_scale_unit("mag", "TRIUX")
    s = _key_spec(meg, "std-cem", rec=REST1, type="mag")
    assert s["names"] == mags["Name"].tolist() and s["unit"] == unit
    epochs = [f"STD epoch_{e}" for e in decoded(s["epochs"])]
    z = decoded(s["variants"][0]["z"]).reshape(len(s["names"]), len(epochs))
    assert np.array_equal(z, mags[epochs].to_numpy(float) * factor)
    flags = read([f for f in select(scan(analysis), "std_noisy_epochs") if f.recording.stem == REST1
                  and f.param("ch") == "Mag"][0], verbatim=True)
    flags = flags.set_index(flags.columns[0]).loc[s["names"], [str(e) for e in decoded(s["epochs"])]]
    noisy = {tuple(p) for p in decoded(s["flags"]["noisy"]).reshape(-1, 2)}
    assert noisy == {(i, j) for i, row in enumerate(flags.to_numpy()) for j, v in enumerate(row) if str(v) == "True"}
    assert noisy, "the fixture's noisy cell is flagged"


def test_the_distribution_draws_every_channel_s_value(made, meg):
    table = _table(made[0], "ptp_per_channel", REST1)
    grads = table[table["Type"] == "grad"]
    factor, _unit = amplitude_scale_unit("grad", "TRIUX")
    s = _key_spec(meg, "ptp-dist", rec=REST1, type="grad")
    (box,) = [t for t in s["data"] if t["type"] == "box"]
    assert np.array_equal(np.sort(decoded(box["x"])), np.sort(grads["PtP all"].to_numpy(float) * factor))
    dots = np.concatenate([decoded(t["x"]) for t in s["data"] if t["type"] == "scatter" and t.get("meta") != "qc"])
    assert np.array_equal(np.sort(dots), np.sort(grads["PtP all"].to_numpy(float) * factor))


def test_the_mains_map_is_the_value_the_recording_s_summary_holds_bit_for_bit(made, meg):
    summary = _table(made[0], "channel_summary", REST1).set_index("name")
    s = _key_spec(meg, "psd-mains", view="boxes", rec=REST1, type="mag")
    (layer,) = s["layers"]
    values = decoded(layer["values"])
    assert np.array_equal(values, summary.loc[layer["names"], "mains_peak_ratio"].to_numpy(float))
    flat = _key_spec(meg, "psd-mains", view="2d", rec=REST1, type="mag")
    (dots,) = [t for t in flat["data"] if t.get("name") == "sensors"]
    assert len(dots["customdata"]) == len(layer["names"])


def test_the_std_and_ptp_maps_open_on_the_whole_recording_the_flags_value_the_others_one_choice_away(made, meg):
    """R1 (3.3c2o, reversing G2): each channel's value over the whole recording first (the noisy and flat flags are
    decided on it), its median over the epochs and PtP's 95th percentile (the dataset PtP map's) on the same card,
    each in every view; the choices, the card's title and each figure's color bar say which, and the line under the
    map which value the flags use (tagged QC); the values the stored tables'."""
    factor, _unit = amplitude_scale_unit("mag", "TRIUX")
    for measure, kind, col in (("std", "std_per_channel", "STD"), ("ptp", "ptp_per_channel", "PtP")):
        table = _table(made[0], kind, REST1)
        mags = table[table["Type"] == "mag"].set_index("Name")
        epochs = mags[[c for c in mags.columns if str(c).startswith(f"{col} epoch_")]].to_numpy(float) * factor
        want = {"": (mags[f"{col} all"].to_numpy(float) * factor, f"{col} of the recording"),
                "med": (np.nanmedian(epochs, axis=1), f"Median {col} of the epochs"),
                "q95": (np.nanpercentile(epochs, 95, axis=1), f"95th percentile {col} of the epochs")}
        values = ("", "med", "q95") if measure == "ptp" else ("", "med")
        card = meg.card(f"{measure}-map").html
        assert re.findall(r'data-figvalue="([^"]*)" data-title', card) == list(values), measure
        buttons = re.findall(r'data-figvalue="[^"]*" data-title="[^"]*">([^<]+)</button>', card)
        assert buttons[:2] == [f"{col} of the whole recording", f"Median {col} of the epochs"], buttons
        assert f"{col} of each channel over the whole recording, on the head" in card
        flags = re.findall(r"<span data-qc-inline='1'>([^<]+)</span>", card)
        assert flags and all("flagged" in f and "whole recording" in f for f in flags), flags
        assert any("on this value" in f for f in flags) and any("not on this value" in f for f in flags)
        for v in values:
            suffix = f".{v}" if v else ""
            (layer,) = _key_spec(meg, f"{measure}-map", view="boxes" + suffix, rec=REST1, type="mag")["layers"]
            got = dict(zip(layer["names"], decoded(layer["values"])))
            assert np.allclose([got[n] for n in mags.index], want[v][0], rtol=1e-9), (measure, v)
            assert layer["what"] == want[v][1], (measure, v)
            for view in ("2d", "3d"):
                assert json.dumps(_key_spec(meg, f"{measure}-map", view=view + suffix, rec=REST1, type="mag")).count(
                    want[v][1]), (measure, v, view)
        assert np.abs(want[""][0] - want["med"][0]).max() > 0, "the two values differ in the fixture"


def test_every_figure_card_offers_a_download_and_no_style_menu_offers_rotation(made):
    """R8: every card holding a figure has the Download button (page.js openDownload: PNG at three qualities, SVG for
    a 2-D figure), a card of text or numbers alone has none; R7: no Style menu offers Rotation (the camera is the
    reader's, turned by hand)."""
    for report in made[3].values():
        cards = re.findall(r'<article class="card"[^>]*>(.*?)</article>', "".join(report.texts.values()), re.S)
        figures = [c for c in cards if 'data-spec="' in c]
        button = "data-download aria-haspopup"   # the figure's (the settings card's .ini download is another)
        assert figures and all(button in c for c in figures)
        assert not any(button in c for c in cards if 'data-spec="' not in c)
    page_js = (Path(PARTS.__file__).parent / "assets" / "page.js").read_text(encoding="utf-8")
    assert 'title: "Rotation"' not in page_js


def test_qc_results_and_quality_metrics_are_the_words_and_qc_results_hide_with_qc(made):
    """R2: "QC results" for "The numbers" (a section of QC cards only: its heading, its grid and its index link
    tagged QC, so QC off leaves nothing of it), "Quality metrics" for "Measures" (the menu's group, the recordings
    table); R3: the brand says the version of MEEGqc that wrote the report."""
    from meg_qc.report.info import meegqc_version

    for report in made[3].values():
        text = "".join(report.texts.values())
        assert "The numbers" not in text and ">Measures<" not in text and "Measures computed" not in text
        assert '<button type="button" aria-expanded="true">Quality metrics</button>' in text
        heads = re.findall(r'<div class="section-head" id="([a-z]+-numbers)"( data-qc="1")?><h2>([^<]+)</h2>', text)
        assert heads and all(qc and title == "QC results" for _id, qc, title in heads), heads
        for anchor, _qc, _t in heads:
            assert re.search(rf'<a href="#{anchor}" data-anchor="{anchor}" data-qc="1">QC results</a>', text) or \
                f'data-anchor="{anchor}"' not in text, anchor
        version = meegqc_version()
        if version != "unknown":
            assert f'<span class="brand-name">MEEGqc <span class="brand-version">{version}</span></span>' in text


def test_the_drift_page_draws_the_stored_drift_and_flags_the_drifting_channels(made, meg):
    """R9: the drift size on the head (every view, each type and MAG and GRAD), its distribution with the threshold
    and the drifting channels (QC), the slow parts over time (each centered on its mean, the drifting ones again over
    them, QC), the QC results; every value the stored Drift table's and DRIFT block's."""
    factor, unit = amplitude_scale_unit("grad", "TRIUX")
    table = _table(made[0], "drift_per_channel", REST1)
    block = _table(made[0], "simple_metrics", REST1)["DRIFT"]["DRIFT_all_time_series"]["grad"]
    grads = table[table["Type"] == "grad"].set_index("Name")
    (layer,) = _key_spec(meg, "drift-map", view="boxes", rec=REST1, type="grad")["layers"]
    got = dict(zip(layer["names"], decoded(layer["values"])))
    assert np.allclose([got[n] for n in grads.index], grads["Drift"].to_numpy(float) * factor, rtol=1e-9)
    assert layer["what"] == "Drift" and layer["unit"] == unit == "fT/cm"
    marks = [m for m in _key_spec(meg, "drift-map", view="boxes", rec=REST1, type="grad")["marks"]]
    assert [m["names"] for m in marks] == [list(block["details"]["drifting_ch"])]
    three = _key_spec(meg, "drift-map", view="3d", rec=REST1, type="grad")
    assert three["marks3d"][0]["names"] == list(block["details"]["drifting_ch"]) and three["marks3d"][0]["key"] == "high"
    dist = _key_spec(meg, "drift-dist", rec=REST1, type="grad")
    (line,) = [s for s in dist["layout"]["shapes"] if s.get("name") == "qc"]
    assert line["x0"] == pytest.approx(block["threshold"] * factor, rel=1e-12)
    traces = _key_spec(meg, "drift-traces", rec=REST1, type="grad")
    cols = [c for c in grads.columns if str(c).startswith("Drift_sec_")]
    slow = grads[cols].to_numpy(float) * factor
    lines = {t["meta"]: decoded(t["y"]) for t in traces["data"] if t.get("meta") and t.get("meta") != "qc"}
    for name, row in zip(grads.index, slow):
        assert np.allclose(lines[name], row - row.mean(), atol=1e-9 * np.abs(row).max()), name
    assert [t["name"] for t in traces["data"] if t.get("meta") == "qc"][:1] == [f"drifting ({len(block['details']['drifting_ch'])})"]
    assert np.allclose(decoded(traces["shared"]["drift_times"]) if "drift_times" in traces.get("shared", {}) else
                       decoded(traces["data"][0]["x"]), [float(c[10:]) for c in cols])
    numbers = meg.card("drift-numbers")
    assert numbers.qc and f"{len(block['details']['drifting_ch'])} (" in numbers.html
    assert "below 0.1 Hz ([Drift] freq_max)" in numbers.html


def test_a_recording_without_drift_has_no_drift_figure_and_about_says_why(made, meg):
    """R9: the recording whose outputs hold no drift (too short: the calculation's note) has no key on the drift
    page, and its facts on About this report say why; the others say how their drift was measured."""
    smt = "sub-01_task-smt"
    for cid in ("drift-map", "drift-dist", "drift-traces", "drift-numbers"):
        assert not [k for k in meg.card(cid).keys if k.get("rec") == smt], cid
    facts = meg.card("about-facts").html
    assert SA.NO_DRIFT[1]["description"].replace("[", "[") in facts.replace("&#x27;", "'")
    assert "the slow part below 0.1 Hz ([Drift] freq_max)" in facts


def test_about_states_the_filters_and_the_eeg_reference_recorded_and_applied(made):
    """R10: the filters by kind of measure, and for EEG the reference recorded (eeg.json) and applied with its
    details (the channel left out of the robust average and why, the electrode without a position, the iterations);
    a map says which electrode has no position."""
    eeg = made[3]["eeg"]
    facts = eeg.card("about-facts").html.replace("&#x27;", "'")
    for row in ("Amplitude band (STD, PtP and their epochs)", "Spectral high-pass (PSD, aperiodic slope, muscle)",
                "ECG, EOG and head motion", "Recorded reference", "FCz (sub-01_task-oddball_eeg.json, EEGReference)",
                "Reference applied", SA.EEG_REFERENCE["description"], "Left out of the reference",
                "O2 (correlates with no other channel)", "Electrodes without a position", "Robust average",
                "stable after 2 iterations", "Electrode positions", SA.EEG_POSITIONS["description"]):
        assert row in facts, row
    note = re.findall(r'<p class="note">([^<]*electrodes? (?:has|have) no position[^<]*)', eeg.card("std-map").html)
    assert note and "1 of 8 electrodes has no position, so it is not on the map: O1." in note[0], note


def test_no_number_of_a_figure_is_written_in_e_notation_where_plain_digits_fit(meg, made):
    """H1: every hover and text template of both subject reports formats its numbers in plain digits with thousands
    separators (``,.3~r``: 1,440 not 1.44e+3), and no text the report writes holds an e-notation number."""
    formats, texts = set(), []

    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str):
            if key in ("hovertemplate", "texttemplate"):
                formats.update(re.findall(r"%\{[^}:]+:([^}]+)\}", x))
            elif key in ("text", "hovertext", "name"):
                texts.append(x)
    for report in made[3].values():
        for spec in report.specs.values():
            walk(spec)
    assert formats and not [f for f in formats if f[-1:] in ("g", "e")], sorted(formats)
    assert not [t for t in texts if re.search(r"\d\.?\d*e[+]\d", t)][:5]


def test_both_types_on_one_map_hold_each_type_with_its_own_scale(meg):
    s = _key_spec(meg, "std-map", view="boxes", rec=REST1, type="both")
    assert [layer["label"] for layer in s["layers"]] == ["GRAD", "MAG"]
    assert s["layers"][0]["range"] != s["layers"][1]["range"]


def test_the_ecg_numbers_count_the_channels_above_the_threshold(made, meg):
    table = _table(made[0], "ecg_per_channel", REST1, source="")
    mags = table[table["Type"] == "mag"]
    threshold = float(re.search(r"correlation_threshold = ([0-9.]+)", meg.card("ecg-numbers").html).group(1))
    above = int((mags["ecg_corr_coeff"].abs() > threshold).sum())
    card = meg.card("ecg-numbers").html
    key = re.search(rf'<div class="key" data-rec="{REST1}" data-type="mag">(.*?)</div></div>', card, re.S).group(1)
    assert f"Channels above |r| {threshold:g}" in key and f"<td>{above} (" in key


def test_a_type_a_recording_lacks_gives_no_value_for_it(meg):
    """The task smt recording has no gradiometer ECG table: no ECG number, map or channel figure of its
    gradiometers (and no "0 of 0")."""
    for card in ("ecg-numbers", "ecg-map", "ecg-aff"):
        keys = meg.card(card).keys
        assert {"rec": "sub-01_task-smt", "type": "mag"} in keys
        assert {"rec": "sub-01_task-smt", "type": "grad"} not in keys, card
        assert {"rec": REST1, "type": "grad"} in keys


def test_the_digitization_draws_the_table_s_points(made, meg):
    table = _table(made[0], "digitization", REST1)
    s = _key_spec(meg, "about-digit", rec=REST1)
    landmarks = [t for t in s["data"] if t.get("name", "").startswith("landmarks")]
    assert landmarks, [t.get("name") for t in s["data"]]
    xs = decoded(landmarks[0]["x"]) if isinstance(landmarks[0]["x"], dict) else np.asarray(landmarks[0]["x"])
    expected = table[table["kind"] == "landmark"]["x"].to_numpy(float)
    assert np.allclose(np.sort(xs), np.sort(expected * 1000)) or np.allclose(np.sort(xs), np.sort(expected))
    assert not [t for t in s["data"] if "head" in str(t.get("name", "")).lower() and t["type"] == "mesh3d"
                and "surface" in str(t.get("name", "")).lower()], "no head surface"


def test_the_aperiodic_fit_line_is_the_calculation_s(made, meg):
    s = _key_spec(meg, "psd-apfit", rec=REST1, type="mag")
    simple = _table(made[0], "simple_metrics", REST1)
    block = simple["PSD"]["PSD_aperiodic"]["mag"]
    (fit,) = [t for t in s["data"] if t.get("name", "").startswith("Fit:") and t.get("line", {}).get("dash")]
    x, y = decoded(fit["x"]), decoded(fit["y"])
    factor, _unit = amplitude_scale_unit("mag", "TRIUX")
    expected = 10 ** (block["offset"] + 2 * np.log10(factor) - block["exponent"] * np.log10(x))
    assert np.allclose(y, expected, rtol=1e-9)


def test_the_aperiodic_view_lists_every_channel_s_fit_and_fits_the_geometric_mean_as_bids_manager(made, meg):
    """S2 and S3 (S1 since 3.3c4: the spectrum the lines are fitted to, not the stored PSD), the fit range as two
    lines, a table of every channel's exponent and R squared (the stored PSDAperiodic table's), and Show: the
    channels' geometric mean with the mean of their fits (the fit of the mean of log power on the same bins)."""
    s = _key_spec(meg, "psd-apfit", rec=REST1, type="mag")
    table = _table(made[0], "psd_aperiodic", REST1)
    mags = table[table["type"].astype(str) == "mag"].set_index("name")
    t = s["channel_table"]
    assert np.allclose(decoded(t["exponent"]), [mags.loc[n, "exponent"] for n in t["names"]], rtol=0, atol=0)
    assert np.allclose(decoded(t["r2"]), [mags.loc[n, "r_squared"] for n in t["names"]], rtol=0, atol=0)
    (geo,) = [x for x in s["data"] if x.get("name", "").startswith("Mean of the ")]
    factor, _unit = amplitude_scale_unit("mag", "TRIUX")
    gx, gy = decoded(geo["x"]), decoded(geo["y"])
    e, o = mags["exponent"].to_numpy(float), mags["offset"].to_numpy(float) + 2 * np.log10(factor)
    assert np.allclose(gy, 10 ** (o.mean() - e.mean() * np.log10(gx)), rtol=1e-9)
    lines = [sh for sh in s["layout"]["shapes"] if sh["type"] == "line" and sh["line"]["color"] == "@p:line.fit"]
    assert sorted(sh["x0"] for sh in lines) == [float(mags["fit_low_hz"].iloc[0]), float(mags["fit_high_hz"].iloc[0])], (
        "the fit range as two lines")
    fitted_on = np.array([float(str(c)[9:]) for c in table.columns if str(c).startswith("Power_Hz_")])
    freqs = decoded([t for t in s["data"] if t.get("meta")][0]["x"])
    assert np.array_equal(freqs, fitted_on), "the spectrum the lines are fitted to, its frequencies"
    show = [c for c in s["controls"] if c["title"] == "Show"][0]
    assert [b["label"] for b in show["buttons"]] == ["Average power", "Geometric mean"]
    # V1: the average in the theme's ink (as prominent in dark as in light); R6: each channel faint by its color's
    # alpha, never by a trace opacity (a group of translucent lines the browser composes on every hover)
    (avg,) = [x for x in s["data"] if x.get("name", "").startswith("Average power")]
    assert avg["line"]["color"] == "@u:fg"
    channels = [x for x in s["data"] if x.get("meta")]
    assert channels and all(x["line"]["color"].endswith("/0.3") and "opacity" not in x for x in channels)


# --------------------------------------------------------------------------- #
# QC marks
# --------------------------------------------------------------------------- #
def test_every_qc_mark_is_tagged_and_listed_so_the_switch_hides_it(meg):
    marked = 0
    for sid, spec in meg.specs.items():
        qc = spec.get("qc", {"traces": [], "shapes": [], "annotations": []})
        tagged = [i for i, t in enumerate(spec.get("data", [])) if t.get("meta") == "qc"]
        assert tagged == qc["traces"], sid
        for what in ("shapes", "annotations"):
            named = [i for i, x in enumerate(spec.get("layout", {}).get(what, [])) if x.get("name") == "qc"]
            assert named == qc[what], (sid, what)
        marked += len(tagged)
    assert marked > 50


def test_the_noisy_channel_is_ringed_on_every_view_of_its_measure(meg):
    noisy = SA.NOISY["mag"]
    s = _key_spec(meg, "std-map", view="2d", rec=REST1, type="mag")
    rings = [t for t in s["data"] if t.get("meta") == "qc" and t.get("text")]
    assert rings and any(noisy in str(t["text"]) for t in rings)
    # in 3-D the page draws the marks over the scene (R4): data the spec holds, never a trace of the scene
    three = _key_spec(meg, "std-map", view="3d", rec=REST1, type="mag")
    assert any(noisy in m["names"] for m in three["marks3d"]) and not three["qc"]["traces"]
    boxes = _key_spec(meg, "std-map", view="boxes", rec=REST1, type="mag")
    assert any(noisy in json.dumps(m) for m in boxes["marks"])


def test_the_gqi_cards_name_no_layout_s_path(meg):
    """What the GQI cards say is the same in every layout: no folder or file name of the GQI's tables (a
    conversion between layouts changes those, never a report's text but its settings row)."""
    from meg_qc.outputs import kinds as K

    for card in ("ov-gqi", "gqi-bar", "gqi-table"):
        text = re.sub(r"<[^>]+>", " ", meg.card(card).html)
        for marker in (K.SUMMARY_REPORTS, K.GROUP_METRICS, "desc-", "{meg,eeg}", ".tsv"):
            assert marker not in text, (card, marker)


def test_the_qc_cards_are_the_flag_parts(meg):
    for card in meg.cards:
        assert card.qc == PARTS.BY_ID[card.part].qc, card.id
    assert {c.id for c in meg.cards if c.qc} >= {"std-numbers", "fd-ranked", "gqi-bar"}


# --------------------------------------------------------------------------- #
# The parts a selection builds
# --------------------------------------------------------------------------- #
def test_parts_build_only_what_they_select_and_the_page_says_so(tmp_path):
    _analysis, report, _path = _built(tmp_path, ReportOptions(parts=("std",)))
    assert report.pages == ["about", "std"]
    assert {c.part for c in report.cards} <= {p.id for p in PARTS.PARTS if p.id.startswith("subject.std.")} | {
        "subject.about.information"}
    text = next(iter(report.texts.values()))
    assert "This report holds only the parts --parts std gives" in text and "--parts std" in text


def test_a_skipped_part_is_not_built(tmp_path):
    _analysis, report, _path = _built(tmp_path, ReportOptions(skip_parts=("subject.std.map", "flags")))
    built = {c.part for c in report.cards}
    assert "subject.std.map" not in built and "subject.std.distribution" in built
    assert "subject.findings.flags" not in built, "a part's name selects it"
    assert "findings" in report.pages and "subject.findings.outliers" in built


def test_a_selection_that_leaves_the_subject_report_nothing_is_refused(tmp_path):
    SA.analysis(tmp_path / "ds", gqi_attempts=0, summaries=False)
    with pytest.raises(ValueError, match="--list-parts"):
        make_subject_reports(str(tmp_path / "ds"), report_options=ReportOptions(parts=("dataset.std",)))


def test_the_selected_parts_are_the_definition_s():
    assert PARTS.selected("subject") == frozenset(p.id for p in PARTS.PARTS if p.level == "subject" and p.default)
    only = PARTS.selected("subject", PARTS.Selection(("psd.spectra",)))
    assert only == {"subject.psd.spectra"} | {p.id for p in PARTS.PARTS if p.level == "subject" and p.required}


# --------------------------------------------------------------------------- #
# Its forms and its detail
# --------------------------------------------------------------------------- #
def test_the_folder_form_holds_the_same_report_one_page_per_file(tmp_path, meg):
    from meg_qc.outputs.split_reports import is_split_folder
    from meg_qc.report.page import asset_names

    _analysis, report, path = _built(tmp_path, ReportOptions(split_output=True))
    folder = path.with_suffix("")
    assert is_split_folder(folder) and not path.exists()
    names = {p.name for p in folder.iterdir()}
    css, js = asset_names()
    pages = {"index.html"} | {f"{k:02d}-{p}.html" for k, p in enumerate([p for p in meg.pages if p != "overview"], 1)}
    assert {n for n in names if n.endswith(".html")} == pages and {css, js} <= names
    assert re.findall(r'id="page-([^"]+)"', report.texts["index.html"]) == ["overview"]
    assert set(report.pages) == set(meg.pages)
    assert {c.id for c in report.cards} == {c.id for c in meg.cards}
    for name, text in report.texts.items():
        own = set(re.findall(r'data-spec="(\d+)"', text))
        held = set(re.findall(r'<script type="application/json" id="s-(\d+)">', text))
        assert own == held, name
        assert 'src="https://' not in text and "http://" not in text.split("<body")[0]


def test_the_detail_options_store_what_they_say(tmp_path):
    _a, full, _p = _built(tmp_path / "full", ReportOptions())
    _a, small, _p = _built(tmp_path / "small", ReportOptions(trace_float32=True, heatmap_float32=True,
                                                             trace_envelope=True))
    traces = [s for s in full.specs.values() if s.get("t") == "longtrace"]
    assert traces and all(s["y"]["dtype"] == "f8" and "envelope" not in s for s in traces)
    small_traces = [s for s in small.specs.values() if s.get("t") == "longtrace"]
    assert small_traces and all(s["y"]["dtype"] == "f4" for s in small_traces)
    long_ones = [s for s in small_traces if s.get("envelope")]
    assert long_ones, "the fixture's traces are longer than 4,000 samples"
    for s in long_ones:
        assert len(decoded(s["y"])) <= 4002 and len(decoded(s["x"])) == len(decoded(s["y"]))
    cems = [s for s in small.specs.values() if s.get("t") == "cem"]
    assert cems and all(v["z"]["dtype"] == "f4" for s in cems for v in s["variants"])
    text = next(iter(small.texts.values()))
    assert "Built with --trace-envelope" in text


def test_a_conversion_between_layouts_changes_the_settings_row_of_the_layout(made):
    """The settings viewer writes output_format as the settings row a conversion changes
    (meg_qc.outputs.report_row); the copied and downloaded .ini follow the row (page.js iniText). Nothing else
    of the page follows from that value: the page marks the changed settings and counts them from each row's
    value and default (page.js markChanged), and the run log's file layout is not repeated."""
    from meg_qc.outputs import report_row as R

    path = made[2]["meg"]
    row = R.SETTINGS_ROW.format(key="output_format", value="meegqc")
    text = path.read_text(encoding="utf-8")
    assert text.count(row) == 1
    converted = b"".join(R.converted_blocks(path, "bids")).decode("utf-8")
    assert converted.count(R.SETTINGS_ROW.format(key="output_format", value="bids")) == 1 and row not in converted
    script = (Path(__file__).resolve().parents[1] / "meg_qc" / "report" / "assets" / "page.js").read_text()
    assert 'k.textContent === "output_format"' in script and "function markChanged(host)" in script
    assert "set-row changed" not in text and "data-text=" not in text
    assert f"<tr class='set-row' data-default='meegqc'>{row}" in text
    assert text.count("<span class='set-changed-total'></span>") == 2 and "File layout" not in text


def test_the_settings_viewer_follows_output_format_in_its_row_alone():
    """The settings of a run in another file layout are the same viewer but the output_format row's value, so a
    conversion between layouts (which rewrites that row alone) gives the page the other layout's run gives."""
    from meg_qc.outputs import report_row as R
    from meg_qc.report.info import PACKAGE_INI, settings_viewer

    text = PACKAGE_INI.read_text(encoding="utf-8")
    bids = re.sub(r"(?m)^(output_format[ \t]*=[ \t]*)\S+", r"\1bids", text)
    assert bids != text
    (a, _raw_a), (b, _raw_b) = (settings_viewer(t, "settings.ini", "settings-ini") for t in (text, bids))
    row = R.SETTINGS_ROW.format
    assert b.count(row(key="output_format", value="bids")) == 1
    assert b.replace(row(key="output_format", value="bids"), row(key="output_format", value="meegqc")) == a


def test_the_sources_are_the_files_the_built_parts_read(meg):
    """The About page lists the files the report read: those of the kinds its parts read (meg_qc.report.parts),
    never another file the recording has (here its epoch summary and profiles; in the BIDS layout the files BIDS
    defines), so the page is the same in every file layout but its settings row."""
    html = meg.card("about-sources").html
    for kind in ("std_per_channel", "psd_per_channel", "ecg_reference", "simple_metrics"):
        assert f"<td>{kind}</td>" in html, kind
    for kind in ("epoch_summary", "psd_profile", "muscle_profile"):
        assert kind not in html, kind


def test_the_report_information_says_how_it_was_built(meg):
    info = meg.card("about-info").html
    for words in ("Built", "by MEEGqc", "GQI attempt 2", "Report command", "--subject-report"):
        assert words in info, words
    assert "the defaults: every part, full detail, one file" in info
    options = meg.card("about-options").html
    assert "full: every stored sample of the long traces" in options and "every part" in options


# --------------------------------------------------------------------------- #
# The figures of heartbeats, blinks, events and head motion
# --------------------------------------------------------------------------- #
def test_the_mean_wave_draws_the_reference_s_waveform_rows_only(made, meg):
    """A reference table has one row per sample and its mean wave in its first rows (3.1h item 1, kept)."""
    ref = _table(made[0], "ecg_reference", REST1, source="")
    s = _key_spec(meg, "ecg-mean", rec=REST1)
    (wave,) = [t for t in s["data"] if t["name"].startswith("Mean heartbeat")]
    assert len(decoded(wave["x"])) == 41 < len(ref)


def test_the_stimulus_counts_are_events_not_samples():
    """An event is a run of consecutive samples holding one ID (3.1e's fix 5, kept), counted as the calculation
    counts it (mne.find_events with [Epoching] event_dur): the figure, its note and the tables give one count."""
    from meg_qc.report.figures.stimulus import id_events, stimulus_channel

    values = np.array([0, 0, 3, 3, 3, 0, 3, 3, 0, 5, 5, 0], float)
    first, last = id_events(values == 3)
    assert list(first) == [2, 6] and list(last) == [4, 7]
    s = stimulus_channel(np.arange(12) / 10, values, "STI101", sfreq=10.0, event_dur=0.1)
    assert [t["name"] for t in s["data"]] == ["ID 3: 2 events", "ID 5: 1 event"]
    assert s["layout"]["showlegend"] is False, "the rows name their counts: no legend under the time axis"
    assert s["note"].startswith("STI101: 3 events, counted as the calculation counts them")


def test_every_count_of_events_per_id_is_written_on_or_above_its_bar():
    """The lead's E1: IDs seen once drew bars too short to hold their count, and the count was hidden; a count
    goes inside its bar where it fits and above it where it does not, never wider than its bar (so two counts side
    by side do not meet), every bar's count written."""
    from meg_qc.report.figures.events import per_id

    es = {"source": "stim", "all_ids": [1, 2, 4], "id_to_trial_type": {"1": "begin", "4": "video off"},
          "count_before_merge": {"1": 1, "2": 1, "4": 90}, "count_after_merge": {"4": 90}}
    s = per_id({"event_summary": es})
    assert [t["text"] for t in s["data"]] == [[1, 1, 90], [0, 0, 90]]
    for t in s["data"]:
        assert t["textposition"] == "auto" and t["textangle"] == 0 and t["constraintext"] == "both"
        assert t["cliponaxis"] is False, "a count above a bar near the top is not cut"
    assert s["layout"]["uniformtext"] == {"minsize": 9, "mode": "hide"}


def test_a_pulse_the_calculation_does_not_count_is_drawn_apart_and_said():
    """The lead's A2: ds_meg_example_1 sub-009's STI101 holds a one-sample pulse of ID 4 that mne.find_events
    (event_dur 0.002 s) does not count: the figure drew 63 and the tables said 62."""
    from meg_qc.report.figures.stimulus import calculation_events, stimulus_channel

    sfreq = 1000.0
    values = np.zeros(2000)
    for start in (100, 500, 900):
        values[start:start + 200] = 4
    values[1500] = 4          # one sample: shorter than event_dur
    values[1700:1800] = 2
    onsets, ids = calculation_events(values, "STI101", sfreq, 0.002)
    assert list(ids) == [4, 4, 4, 2]
    s = stimulus_channel(np.arange(2000) / sfreq, values, "STI101", sfreq=sfreq, event_dur=0.002)
    rows = {t["name"]: t for t in s["data"]}
    assert set(rows) == {"ID 2: 1 event", "ID 4: 3 events", "ID 4: 3 events: pulses not counted"}
    dotted = rows["ID 4: 3 events: pulses not counted"]
    assert dotted["line"]["dash"] == "dot" and "shorter than [Epoching] event_dur" in dotted["text"][0]
    assert "1 pulse is drawn dotted, not counted: ID 4 at 1.500 s: it lasts 1 sample" in s["note"]


@pytest.mark.parametrize("values, rows", [
    ([0, 0, 0], [0, 2]), ([0, 1, 1, 0], [0, 1, 3]), ([5], [0]), ([1, 1, 2, 2, 2, 3], [0, 2, 5]),
    ([np.nan, np.nan, 1.0], [0, 2]), ([], []),
])
def test_a_channel_drawn_as_a_line_keeps_its_first_its_changes_and_its_last(values, rows):
    from meg_qc.report.figures.stimulus import change_points

    assert list(change_points(np.asarray(values, float))) == rows


def test_the_muscle_score_names_the_band_the_calculation_used(made):
    """[Muscle] muscle_freqs for MEG (its high end below the Nyquist frequency, as the calculation clamps it: the
    fixture's 250 Hz data score 110 to 124 Hz), muscle_freqs_eeg for EEG: the axis and the numbers say the band."""
    for modality, band, setting in (("meg", "110 to 124 Hz", "muscle_freqs"), ("eeg", "20 to 100 Hz", "muscle_freqs_eeg")):
        report = made[3][modality]
        (card,) = [c for c in report.cards if c.id == "muscle-z"]
        title = report.resolved(card.specs[0])["layout"]["yaxis"]["title"]["text"]
        assert band in title, (modality, title)
        (numbers,) = [c for c in report.cards if c.id == "muscle-num"]
        assert f"{band} ([Muscle] {setting})" in numbers.html


def test_the_head_motion_draws_its_thresholds_as_qc(meg):
    s = _key_spec(meg, "head-disp", rec=REST1)
    texts = " ".join(a.get("text", "") for a in s["layout"].get("annotations", []) if a.get("name") == "qc")
    assert "5" in texts and s["qc"]["shapes"]


def test_the_components_figure_marks_the_components_used(meg):
    s = _key_spec(meg, "ecg-ica", rec=REST1)
    assert s["kind"] == "Heatmap"
    assert "ECG" in json.dumps(s["layout"].get("annotations", [])) or "ECG" in json.dumps(s["data"])


# --------------------------------------------------------------------------- #
# CTF midline sensors (the calculation's areas)
# --------------------------------------------------------------------------- #
def test_ctf_midline_sensors_are_in_their_brain_area_not_reference():
    from types import SimpleNamespace

    from meg_qc.calculation.lobes import add_CTF_lobes
    from meg_qc.report.palette import area_color

    names = ["MZF01-4408", "MZC02-4408", "MZP01-4408", "MZO02-4408", "MLF11-4408", "MRT21-4408", "BG1-4408"]
    channels = {"mag": [SimpleNamespace(name=n) for n in names]}
    add_CTF_lobes(channels)
    areas = {ch.name: ch.lobe for ch in channels["mag"]}
    assert areas == {"MZF01-4408": "Frontal", "MZC02-4408": "Central", "MZP01-4408": "Parietal",
                     "MZO02-4408": "Occipital", "MLF11-4408": "Left Frontal", "MRT21-4408": "Right Temporal",
                     "BG1-4408": "Extra"}
    colors = {ch.lobe: ch.lobe_color for ch in channels["mag"]}
    assert len({colors[a] for a in ("Frontal", "Central", "Parietal", "Occipital")}) == 4
    for area in ("Frontal", "Central", "Parietal", "Occipital"):
        assert area_color(area) not in {area_color(a) for a in ("Frontal", "Central", "Parietal", "Occipital")
                                        if a != area}




# --------------------------------------------------------------------------- #
# The lead's review of 3.3c1 (fixed in 3.3c2)
# --------------------------------------------------------------------------- #
def test_a_table_drops_its_empty_columns_aligns_its_numbers_and_says_when_it_scrolls():
    """A1/A3: a column with no value in any row is not drawn (unless kept); a number column is right-aligned, its
    header too; a table of more than LONG_TABLE rows scrolls and says how many rows it holds, a shorter one or a
    table of facts shows every row."""
    from meg_qc.report.markup import LONG_TABLE, table

    t = table(["Name", "Empty", "Count"], [["a", "", "3"], ["b", " ", "12"]], num_cols=(2,))
    assert "Empty" not in t and '<th class="num">Count</th>' in t and '<td class="num">12</td>' in t
    assert "Empty" in table(["Name", "Empty"], [["a", ""]], keep_empty=True)
    many = [[str(k), str(k)] for k in range(LONG_TABLE + 1)]
    assert f"{LONG_TABLE + 1} rows; the table scrolls." in table(["a", "b"], many)
    assert "scrolls" not in table(["a", "b"], many[:LONG_TABLE]) and "scrolls" not in table(["a", "b"], many,
                                                                                               whole=True)


def test_muscle_events_are_said_one_way_with_their_rate():
    """A4: every page says muscle events as their count and their rate per minute, never a share."""
    from meg_qc.report.pages_quality import muscle_rate

    assert muscle_rate(35, 1200.0) == "35 events, 1.75 per minute"
    assert muscle_rate(1, 60.0) == "1 event, 1 per minute"
    assert muscle_rate(4, None) == "4 events" and muscle_rate("x", 60) == "n/a"


def test_the_aperiodic_fit_is_drawn_over_its_range_with_plain_frequency_ticks(meg):
    """A5: the log-log axis of the aperiodic fit is labeled 0.5, 1, 2, 5, 10, 20 Hz (40 Hz at the top of the fit),
    from the fit's range."""
    from meg_qc.report.figures.aperiodic import _hz_ticks

    ticks = _hz_ticks(0.5, 40.0)
    assert ticks["ticktext"] == ["0.5", "1", "2", "5", "10", "20", "40"]
    assert _hz_ticks(1.0, 100.0)["ticktext"] == ["1", "2", "5", "10", "20", "50", "100"]
    spec = _key_spec(meg, "psd-apfit", rec=REST1)
    axis = spec["layout"]["xaxis"]
    assert axis["type"] == "log" and "10" in axis["ticktext"]
    assert set(axis["ticktext"]) <= {"0.5", "1", "2", "5", "10", "20", "40", "50", "100"}, "plain numbers only"


def test_a_measure_s_note_is_one_box():
    """A6: a measure's note is one box: its label and its lines together, each on a line of its own."""
    from meg_qc.report.notes import note_box

    box = note_box(["First <line>.", "Second."], "STD", warn=True)
    assert box == ("<div class='notebox warn'><b>STD</b><span class='nl'>First &lt;line&gt;.</span>"
                   "<span class='nl'>Second.</span></div>")


def test_the_overview_says_the_mains_share_in_percent(meg):
    """A12: the mains share is a percentage on the Overview, as on its own page."""
    text = re.sub(r"<[^>]+>", " ", meg.card("ov-facts").html if any(c.id == "ov-facts" for c in meg.cards)
                  else " ".join(c.html for c in meg.cards if c.page == "overview"))
    assert re.search(r"Mains share, mean of the channels\s+[\d.]+\s*%", text), text[:400]


def test_a_stimulus_table_with_more_ids_than_channels_is_turned():
    """A3: with more trigger IDs than stimulus channels the table has a row per ID and a column per channel."""
    from meg_qc.report.figures.events import _channel_table

    turned = _channel_table({"STI101": {1: 5, 2: 7, 3: 1}})
    assert turned["header"] == ["Event ID", "STI101"]
    assert turned["rows"] == [["ID 1", "5"], ["ID 2", "7"], ["ID 3", "1"], ["Total", "13"]]
    wide = _channel_table({"STI001": {1: 5}, "STI002": {1: 2}})
    assert wide["header"] == ["Channel", "ID 1", "Total"]


def test_the_digitization_card_speaks_of_what_each_modality_digitizes(made):
    """3.3c3 F3 (1): an EEG recording's Digitization card speaks of its electrodes, never of a MEG helmet, flat sensors
    or head coils (it said the MEG words for both)."""
    eeg, meg_ = (made[3][m].card("about-digit").html for m in ("eeg", "meg"))
    assert "electrode" in eeg and not any(w in eeg for w in ("helmet", "lying flat", "head coils"))
    assert "helmet" in meg_ and "head coils" in meg_


def test_a_plugin_s_reference_is_named_as_its_card_names_it(meg):
    """3.3c3 F3 (2): the ECG and EOG cards' view buttons name a plugin's reference by the plugin's name ("MEGnet's
    reference"), never by its source key ("megnet's reference")."""
    for cid in ("ecg-mean", "ecg-ref", "ecg-aff", "eog-mean", "eog-ref", "eog-aff"):
        buttons = dict(re.findall(r'<button[^>]*data-view="([^"]+)"[^>]*>([^<]*)</button>', meg.card(cid).html))
        assert html.unescape(buttons["megnet"]) == "MEGnet's reference", (cid, buttons)


def test_every_threshold_label_is_laid_out_inside_its_figure(made):
    """3.3c3 F2: every threshold label ("noisy above", "flat below", "drifting above") is marked for the page to keep
    inside its plot (``inside``, the side of its line it ``prefers``: noisy and drifting labels right of the line,
    flat ones left of it); placed by the page (assets/page.js placeThresholds, the Node tests of LAY.labelSide and
    LAY.labelRows)."""
    marked = 0
    for report in made[3].values():
        for card in report.cards:
            for sid in card.specs:
                for a in (report.resolved(sid).get("layout") or {}).get("annotations") or []:
                    text = str(a.get("text", ""))
                    if re.match(r"(noisy|flat|drifting) (above|below)", text):
                        marked += 1
                        assert a.get("inside") is True and a.get("prefers") == ("right" if "flat" in text else "left"), \
                            (card.id, text, a)
    assert marked >= 6


# --------------------------------------------------------------------------- #
# 3.3c4: how the calculation prepared the recording, the spectrum the aperiodic line is fitted to, the report defects
# 3.3c3 found. Every value checked against the stored SimpleMetrics and tables, read with json and pandas alone.
# --------------------------------------------------------------------------- #
EEG_REC = "sub-01_task-oddball"
REST2 = "sub-01_task-rest_run-2"
#: SI prefixes as the reports write them.
_PREFIX = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "µ": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3}


def _amounts(text: str, unit: str) -> list:
    """Every amount of ``unit`` (T, T/m, V) a text says, in SI (e.g. "4.56 pT", "62 V")."""
    found = re.findall(r"(\d+(?:\.\d+)?)\s?([fpnµmk]?)" + re.escape(unit) + r"(?![A-Za-z/])", html.unescape(text))
    return [float(v) * _PREFIX[p] for v, p in found]


def _simple(analysis, rec: str) -> dict:
    (found,) = [f for f in select(scan(analysis), "simple_metrics") if f.recording and f.recording.stem == rec]
    return json.loads(Path(found.path).read_text(encoding="utf-8"))


def _page(report, page: str) -> str:
    """A page's HTML, from its section to the next."""
    text = "".join(report.texts.values())
    start = text.index(f'id="page-{page}"')
    end = text.find('<section class="page"', start)
    return text[start:end if end > 0 else len(text)]


def test_the_recording_says_how_the_calculation_prepared_it(made):
    """R1: About > Recording says the projectors the file holds and whether they were applied (and the setting), the
    head localization's signal removed at its frequencies or why not, each type's typical amplitude against its
    sensors' range, and the channels the calculation typed: each read from the stored SimpleMetrics and notes."""
    analysis, _u, _p, reports = made
    for rec in (REST1, REST2, "sub-01_task-smt"):
        block = reports["meg"].card("about-facts").html
        part = block[block.index(f'data-rec="{rec}"'):]
        part = part[:part.find('<div class="key"', 10) if '<div class="key"' in part[10:] else len(part)]
        rows = dict((html.unescape(k), html.unescape(re.sub(r"<[^>]+>", "", v)))
                    for k, v in re.findall(r"<dt>([^<]*)</dt><dd>(.*?)</dd>", part))
        simple = _simple(analysis, rec)
        p, c = simple["PROJECTORS"], simple["CHPI"]
        proj = rows["Projectors (SSP)"]
        assert f"apply_projectors = {p['setting']}" in proj
        for name in p["in_file"] + p["applied"]:
            assert name in proj
        assert proj.startswith(f"{len(p['applied'])} projectors applied to the data before every quality metric"
                               if p["applied"] else f"{len(p['in_file'])} projectors in the file, not applied"
                               if p["in_file"] else "none in the file"), proj
        chpi = rows["Head localization (cHPI)"]
        assert chpi.startswith("removed") == bool(c["removed"])
        assert all(f"{f:g}" in chpi for f in c["frequencies"]) and (c["why_not"] in chpi or c["removed"])
        for t, words in (("mag", "magnetometers"), ("grad", "gradiometers")):
            check = simple["AMPLITUDE_CHECK"][t]
            said = rows[f"Typical amplitude, {words}"]
            got = _amounts(said, check["unit"])
            assert np.isclose(got[0], check["typical"], rtol=5e-3), (said, check)
            assert np.isclose(got[1], check["low"]) and np.isclose(got[2], check["high"]) and "within" in said
    eeg = reports["eeg"].card("about-facts").html
    simple = _simple(analysis, EEG_REC)
    assert SA.TYPED_NOTE in html.unescape(eeg), "the channels typed by their names, where the channel types are"
    assert html.unescape(eeg).count(SA.TYPED_NOTE) == 1, "said once (not again among the notes)"
    assert html.unescape(eeg).count(SA.EEG_REFERENCE["description"]) == 1, "R2 (b): the reference said once"
    assert "Head localization" not in eeg, "no cHPI row for EEG"
    warning = re.search(r"<div class='notebox warn'><b>EEG amplitudes</b>(.*?)</div>", eeg).group(1)
    check = simple["AMPLITUDE_CHECK"]["eeg"]
    assert np.isclose(_amounts(warning, "V")[0], check["typical"]) and "Nothing was rescaled" in warning
    assert "outside what such sensors can record" in html.unescape(eeg)


def test_an_implausible_amplitude_is_said_at_the_top_of_every_page_of_amplitudes(made):
    """R1: a recording whose typical amplitude is outside what its sensors can record says so at the top of every
    page that shows its amplitudes (Overview, What to look at, STD, PtP, Drift, PSD, ECG, EOG), with that recording
    and type (the switches show it), the value as stored and as the report shows it; never on the other pages, and
    never on a recording that is plausible."""
    analysis, _u, _p, reports = made
    check = _simple(analysis, EEG_REC)["AMPLITUDE_CHECK"]["eeg"]
    for page in reports["eeg"].pages:
        body = _page(reports["eeg"], page)
        alerts = re.findall(r'<div class="alert" data-rec="([^"]+)" data-type="([^"]+)" role="note">(.*?)</div></div>',
                            body)
        if page in ("overview", "findings", "std", "ptp", "drift", "psd", "ecg", "eog"):
            assert [(r, t) for r, t, _x in alerts] == [(EEG_REC, "eeg")], page
            text = html.unescape(alerts[0][2])
            assert "The EEG channels' amplitudes are implausible" in text
            assert np.isclose(_amounts(text, "V")[0], check["typical"])
            factor, unit = amplitude_scale_unit("eeg", "")
            shown = re.search(r"\(([\d.e+]+) " + unit + " as this report shows its values\\)", text).group(1)
            assert np.isclose(float(shown), check["typical"] * factor, rtol=5e-3)
        else:
            assert not alerts, page
    for page in reports["meg"].pages:
        assert 'class="alerts"' not in _page(reports["meg"], page), "every MEG type is plausible"


def test_the_aperiodic_figure_draws_the_spectrum_the_line_is_fitted_to(made, meg):
    """R1: every channel's line is its stored fitted spectrum (PSDAperiodic Power_Hz_<f>), the average the mean of the
    type's rows, the fit the stored line; the bins the fit left out (SimpleMetrics bins_left_out_hz) ringed on the
    average and named in the note, which says a straight line cannot follow a spectrum that bends."""
    analysis = made[0]
    factor, _unit = amplitude_scale_unit("mag", "TRIUX")
    for rec, rings in ((REST1, False), (REST2, True)):
        s = _key_spec(meg, "psd-apfit", rec=rec, type="mag")
        table = _table(analysis, "psd_aperiodic", rec)
        mags = table[table["type"].astype(str) == "mag"].set_index("name")
        cols = [c for c in mags.columns if str(c).startswith("Power_Hz_")]
        freqs = np.array([float(c[9:]) for c in cols])
        for tr in [t for t in s["data"] if t.get("meta")]:
            assert np.allclose(decoded(tr["y"]), mags.loc[tr["meta"], cols].to_numpy(float) * factor ** 2, rtol=1e-6)
        (avg,) = [t for t in s["data"] if t.get("name") == "Average power of the channels"]
        mean = mags[cols].to_numpy(float).mean(axis=0) * factor ** 2
        assert np.allclose(decoded(avg["y"]), mean, rtol=1e-9)
        left = _simple(analysis, rec)["PSD"]["PSD_aperiodic"]["bins_left_out_hz"]
        marks = [t for t in s["data"] if str(t.get("name", "")).startswith("Left out of the fit")]
        assert bool(marks) == rings == bool(left)
        if marks:
            at = np.isin(freqs, left)
            assert np.allclose(decoded(marks[0]["x"]), freqs[at]) and np.allclose(decoded(marks[0]["y"]), mean[at])
            assert "Left out of the fit: 2 to 2.5 Hz and 30 Hz" in s["note"]
        else:
            assert "No bin of it was left out of the fit." in s["note"]
        r2 = _simple(analysis, rec)["PSD"]["PSD_aperiodic"]["mag"]["r_squared"]
        assert f"A straight line cannot follow a spectrum that bends: R squared, {r2:.2f} for the average" in s["note"]
        assert "a little off" not in json.dumps(s)
    page = "".join(meg.texts.values())
    assert "a little off" not in page and "the two spectra differ" not in page


def test_without_the_fitted_spectra_no_aperiodic_figure_is_drawn():
    """R1: outputs written before the calculation stored the spectra its lines are fitted to draw no aperiodic figure
    (the fit's numbers stay in their card): a line over another spectrum would be read as a bad fit."""
    from meg_qc.report.figures.aperiodic import aperiodic_fit
    from meg_qc.report.measures import Aperiodic

    ap = Aperiodic("mag", ["A"], np.array([1.0]), np.array([-26.0]), np.array([0.9]), "linear", 2.0, 40.0,
                   {"exponent": 1.0, "offset": -26.0, "r_squared": 0.9}, {})
    assert aperiodic_fit(ap, {}, (1e15, "fT")) is None


def test_an_artifact_page_without_a_reference_says_what_the_calculation_noted():
    """R1: an ECG page whose recordings have no usable reference (an EEG recording's ECG channel without a heartbeat
    found, which cannot be reconstructed without MEG channels) says the calculation's notes, grouped by recording; without notes, that no
    channel or reference was found."""
    from types import SimpleNamespace

    from meg_qc.report.pages_artifacts import _why_absent

    lines = ["No heartbeat was found in the ECG channel: it was dropped from the analysis.",
             "The ECG cannot be reconstructed: MNE makes it from MEG channels, which this recording has none of."]
    recs = [SimpleNamespace(label=f"task arithmetic, run {k}", notes=lambda section: lines if section == "ECG" else [],
                            simple={}) for k in (1, 2)]
    said = html.unescape(_why_absent(recs, "ecg"))
    assert said.startswith("The heartbeats were not measured: no recording of this subject has a usable ECG reference.")
    assert all(x in said for x in lines) and said.count("No heartbeat was found") == 1, "one box for the two recordings"
    assert "task arithmetic, run 1; task arithmetic, run 2" in said
    quiet = [SimpleNamespace(label="x", notes=lambda section: [], simple={})]
    assert _why_absent(quiet, "eog").startswith("No EOG channel or reference was found")


@pytest.mark.parametrize("n", [1, 10, 12, 13, 30])
def test_a_note_shows_every_line_a_long_one_folding_after_its_first_ten(n):
    """3.3c4's defect: an ECG/EOG reference card showed the first ten lines of the calculation's note, the Overview's
    notes and a measure's note card the first twelve. Every line is shown: a note of at most twelve unfolded, a
    longer one its first ten and the rest folded under "N more lines" (opened in Read mode and in print)."""
    from meg_qc.report.notes import note_box

    lines = [f"Line {k} of the note <{k}>" for k in range(1, n + 1)]
    box = note_box(lines, "What the calculation noted")
    said = re.findall(r"<span class='nl'>(.*?)</span>", box)
    assert [html.unescape(x) for x in said] == lines, "every line once, in order"
    folded = re.findall(r"<details class='nl-more'><summary>(\d+) more lines</summary>(.*?)</details>", box)
    if n <= 12:
        assert folded == []
    else:
        ((count, inside),) = folded
        assert int(count) == n - 10 and inside.count("<span class='nl'>") == n - 10
        assert box.index("<details") > box.index(f">{html.escape(lines[9], quote=False)}<")


def test_every_note_card_shows_every_line_of_a_long_note(tmp_path):
    """The reference card, the Overview's notes and a measure's note card of a recording whose ECG and STD notes hold
    fifteen lines: each line on the page, the last five folded."""
    analysis = SA.analysis(tmp_path / "ds", gqi_attempts=0)
    found = [f for f in select(scan(analysis), "report_texts") if f.recording.stem == REST1]
    (strings,) = found
    long = {key: [f"{key} line {k}: what the calculation noted." for k in range(1, 16)] for key in ("ECG", "STD")}
    data = json.loads(strings.path.read_text())
    data.update({key: "".join(f"<p>{x}</p>" for x in lines) for key, lines in long.items()})
    strings.path.write_text(json.dumps(data))
    subject_reports("01", analysis, "ds", ReportOptions(), ["meg"])
    report = EP.read_report(path_for(analysis, "subject_report", subject="01", modality="meg"))
    for card, key in (("ecg-info", "ECG"), ("ov-notes", "ECG"), ("ov-notes", "STD"), ("std-note", "STD")):
        said = html.unescape(report.card(card).html)
        assert all(line in said for line in long[key]), (card, key)
        assert "5 more lines</summary>" in said, card


def test_a_settings_file_that_is_not_utf8_is_said_never_silently_changed(tmp_path):
    """R3 (3): the settings the calculation used are read as UTF-8; a file that is not (a comment saved in Latin-1)
    is shown with a sentence naming the file and the byte, and its settings still read."""
    analysis = SA.analysis(tmp_path / "ds", gqi_attempts=1)
    (used,) = select(scan(analysis), "used_settings")
    raw = Path(used.path).read_bytes()
    Path(used.path).write_bytes(raw.replace(b"[GENERAL]", b"# r\xe9sum\xe9 of the run\n[GENERAL]", 1))
    position = raw.index(b"[GENERAL]") + 4
    problem = (f"{Path(used.path).name} is not UTF-8 text: its byte {position} (0xe9) and any other that does not read "
               "as UTF-8 are shown as \ufffd here; the file itself is unchanged.")
    subject_reports("01", analysis, "ds", ReportOptions(), ["meg"])
    report = EP.read_report(path_for(analysis, "subject_report", subject="01", modality="meg"))
    settings = html.unescape(report.card("about-settings").html)
    assert problem in settings and "notebox warn" in settings
    from meg_qc.report.info import read_text

    text, said = read_text(used.path)
    assert said == problem and "r\ufffdsum\ufffd" in text
    assert read_text(used.path)[1] == problem, "the file itself unchanged"
    assert read_text(Path(SA.SETTINGS)) == (Path(SA.SETTINGS).read_text(encoding="utf-8"), "")


def test_the_report_shows_every_path_from_the_dataset_s_own_folder():
    """R3 (6): the calculation's and the report's commands and the output, as the report information shows them:
    every path from the dataset's own folder (a file outside it by its name), the Python's own path left out; the
    same rule at every level."""
    from meg_qc.report.info import report_information

    home = "/Users/someone"
    calc = {"command": f"run_megqc --inputdata {home}/data/ds_camcan --derivatives_output /scratch/out/ds_camcan "
                       f"--config {home}/settings/light.ini --n_jobs 2",
            "software": f"MEEGqc 1.2.0; Python 3.12.13 ({home}/envs/meegqc/bin/python); mne 1.13.2",
            "output": "/scratch/out/ds_camcan/ds_camcan/derivatives/MEEGqc", "dataset": f"{home}/data/ds_camcan",
            "settings": f"{home}/settings/light.ini"}
    out = report_information(built="2026-12-10 10:00:00", calc=calc, summaries=[], attempts=[],
                             report_command=f"run-meegqc-plotting --inputdata {home}/data/ds_camcan --subject-report",
                             options=[], parts_note="")
    text = html.unescape(out)
    assert home not in text and "/scratch" not in text
    assert ("run_megqc --inputdata ds_camcan --derivatives_output ds_camcan --config light.ini --n_jobs 2" in text)
    assert "<code>ds_camcan/derivatives/MEEGqc</code>" in text and "Python 3.12.13; mne 1.13.2" in text
    assert "run-meegqc-plotting --inputdata ds_camcan --subject-report" in text
    assert "Every path is shown from the dataset's own folder" in text
    from meg_qc.report.info import shown_path, shown_paths

    assert shown_path(r"C:\Users\x\ds\sub-01\file.fif", ["ds"]) == "ds/sub-01/file.fif"
    assert shown_path("~/data/elsewhere.ini", ["ds"]) == "elsewhere.ini"
    assert shown_paths("a --x=/abs/ds/y and http://site/a", ["ds"]) == "a --x=ds/y and http://site/a"
    plain = report_information(built="b", calc={}, summaries=[], attempts=[], report_command="run-meegqc-plotting",
                               options=[], parts_note="")
    assert "Every path is shown" not in plain


def test_the_digitization_names_eeg_electrodes_electrodes(made):
    """R3 (5): the digitization's legend calls an EEG recording's sensors electrodes, a MEG recording's sensors."""
    titles = {}
    for m in ("meg", "eeg"):
        report = made[3][m]
        (sid,) = report.card("about-digit").specs[:1]
        titles[m] = [t["legendgrouptitle"]["text"] for t in report.resolved(sid)["data"] if t.get("legendgrouptitle")]
    assert titles == {"meg": ["Sensors by brain area"], "eeg": ["Electrodes by brain area"]}
    from meg_qc.report.figures.digitization import _sensor_word

    assert _sensor_word(["mag", "grad", "eeg"]) == "Sensors and electrodes"


def test_a_card_whose_choice_shows_no_figure_says_so_in_its_menus():
    """R3 (1): the Download menu (and the Style menu) of a card whose choice shows no figure says what is true:
    a figure being drawn only when one is shown; a table is offered as CSV; otherwise nothing to download (the page
    script; the browser check exercises every menu)."""
    script = (Path(PARTS.__file__).parent / "assets" / "page.js").read_text(encoding="utf-8")
    body = script[script.index("function openDownload"):script.index("function noFigure")]
    assert '"The figure is being drawn."' not in script
    assert "noFigure(card, \"nothing to download\")" in body and "saveTable(card, tb)" in body
    rule = script[script.index("function noFigure"):script.index("function saveTable")]
    assert 'some(isShown) ? "The figure is being drawn: open this menu again in a moment."' in rule
    assert "noFigure(card, \"no style to choose\")" in script


def test_a_page_without_data_carries_no_alert():
    """R1: the amplitude alert is on pages that show amplitudes; a page without data (an ECG page of a recording
    without a usable reference) says why it has none and carries no alert, at every level."""
    from types import SimpleNamespace

    from meg_qc.report import dataset, multi, subject
    from meg_qc.report.page import Key

    entry = SimpleNamespace(name="ecg", label="ECG (heartbeats)", description="", group="Quality metrics")
    me = SimpleNamespace(alerts=lambda name: [Key(type="eeg", html="<b>alert</b>")])
    for level in (subject, dataset, multi):
        assert level.Builder.page(me, entry, [], uses=(), absent="No ECG values.").alerts == []
        assert [k.type for k in level.Builder.page(me, entry, [], uses=()).alerts] == ["eeg"]


def test_a_type_ranked_against_no_reference_says_the_calculation_s_sentence(made, meg):
    """R1 (C2's flat-type sentence): where the calculation ranked no channel of a type against the EOG (every one flat
    at the blinks: its SimpleMetrics hold a sentence in place of the type's ranking), the EOG cards of that recording
    and type say the sentence instead of a figure; the other recordings and types keep theirs."""
    simple = _simple(made[0], REST2)
    sentence = simple["EOG"]["all_channels_ranked_by_EOG_contamination_level"]["grad"]
    assert isinstance(sentence, str) and sentence == SA.UNRANKED[3]
    for cid in ("eog-aff", "eog-numbers", "eog-map"):
        card = meg.card(cid).html
        keys = re.split(r'(?=<div class="key")', card)
        grad = [k for k in keys if f'data-rec="{REST2}" data-type="grad"' in k]
        assert grad and sentence in html.unescape(grad[0]) and "data-spec" not in grad[0], cid
        mag = [k for k in keys if f'data-rec="{REST2}" data-type="mag"' in k]
        assert mag and sentence not in html.unescape(mag[0]), cid
    assert sentence not in html.unescape(meg.card("ecg-aff").html)


def _keys_of(report, card_id: str, **attrs) -> list:
    """The HTML of a card's keys whose switches are ``attrs``."""
    keys = re.split(r'(?=<div class="key")', report.card(card_id).html)
    return [k for k in keys if all(f'data-{a}="{v}"' in k.split(">", 1)[0] for a, v in attrs.items())]


def test_a_channel_not_ranked_against_the_reference_is_counted_apart_with_its_reason(made, meg):
    """R1 (C3's not_ranked): a magnetometer the calculation did not rank against the ECG (flat at the heartbeats: in
    the type's ``not_ranked`` with its reason, n/a in the ECG table) is out of the channel figure, the map and the
    counts of the ranked channels, and said apart with its reason under the figure and the map, in the numbers, the
    Overview's key numbers and What to look at; never as a NaN or a placeholder. The other recordings keep theirs."""
    from meg_qc.report.figures.common import percent

    _raw, _metric, _t, name, reason = SA.NOT_RANKED
    ranking = _simple(made[0], REST2)["ECG"]["all_channels_ranked_by_ECG_contamination_level"]["mag"]
    assert ranking["not_ranked"] == {name: reason} and name not in ranking["details"]
    table = _table(made[0], "ecg_per_channel", REST2, source="")
    mags = table[table["Type"] == "mag"]
    assert mags.loc[mags["Name"] == name, "ecg_corr_coeff"].isna().all(), "the table gives it no correlation"
    ranked = mags[mags["Name"] != name]
    threshold = float(re.search(r"correlation_threshold = ([0-9.]+)", meg.card("ecg-numbers").html).group(1))
    above = int((ranked["ecg_corr_coeff"].abs() > threshold).sum())
    sentence = f"Not ranked against the mean ECG wave: {name} ({reason})."
    for cid in ("ecg-aff", "ecg-map"):
        (key,) = _keys_of(meg, cid, rec=REST2, type="mag")
        assert sentence in html.unescape(key), cid
        assert all(sentence not in html.unescape(k) for k in _keys_of(meg, cid, rec=REST1, type="mag")), cid
    aff = _key_spec(meg, "ecg-aff", rec=REST2, type="mag")
    drawn = [t["hovertemplate"] for t in aff["data"]]
    assert len(drawn) == len(ranked) and not [h for h in drawn if f"<b>{name}</b>" in h]
    assert not [h for h in drawn if re.search(r"\bnan\b|n/a", h)], "no channel without a value drawn"
    (numbers,) = _keys_of(meg, "ecg-numbers", rec=REST2, type="mag")
    said = html.unescape(numbers)
    assert f"<td>Channels ranked</td><td>{len(ranked)}</td>" in said
    assert f"<td>Not ranked</td><td>1: {name} ({reason})</td>" in said
    assert f"<td>{above} ({percent(100 * above / len(ranked))})" in said and "nan" not in said.lower()
    (kpi,) = _keys_of(meg, "ov-kpi", rec=REST2, type="mag")
    assert f"of {len(ranked)} ranked" in html.unescape(kpi) and f"not ranked: {name}" in html.unescape(kpi)
    (found,) = _keys_of(meg, "fd-ranked", rec=REST2, type="mag")
    assert f"of {len(ranked)} ranked channels follow the heartbeats" in html.unescape(found)
    (other,) = _keys_of(meg, "ecg-numbers", rec=REST1, type="mag")
    assert "<td>Channels</td>" in other and "Not ranked" not in other


def test_an_ecg_channel_without_a_heartbeat_is_a_warning_and_no_old_phrase_decides():
    """R1 (C3): the calculation's words for an ECG channel without a heartbeat ("No heartbeat was found in the ECG
    channel: it was dropped ...", "... was found by name but no heartbeat was found in it.", "- No heartbeat found:
    ...") make its metric log line a WARNING and its Overview note a warning box; no report code decides anything by
    the old words ("too noisy")."""
    from types import SimpleNamespace

    from meg_qc.report.build import _log_entry
    from meg_qc.report.pages_overview import OverviewPages

    words = ["No heartbeat was found in the ECG channel: it was dropped from the analysis. Consider checking the quality "
             "of the ECG channel on your recording device.",
             "ECG channel EKG1 was found by name but no heartbeat was found in it.",
             "- No heartbeat found: no peak rises above the mean + 0.6 standard deviations of the channel, so the "
             "amplitudes of its peaks, breaks and bursts are not judged."]
    for line in words:
        assert _log_entry("run", "ECGs", 0, line)["status"] == "WARNING", line
        rec = SimpleNamespace(notes=lambda section, line=line: [line] if section == "ECG" else [])
        assert "notebox warn" in OverviewPages.notes_html(None, rec).html, line
    assert _log_entry("run", "ECGs", 2, "ECG channel used: ECG063.")["status"] == "OK"
    code = [p for d in ("report", "plotting") for p in (Path(__file__).parents[1] / "meg_qc" / d).rglob("*.py")]
    code += sorted(p for p in (Path(__file__).parents[1] / "meg_qc").glob("*.py")
                   if p.name.startswith(("summaries", "summary_")))
    assert [p.name for p in code if "too noisy" in p.read_text(encoding="utf-8")] == []
