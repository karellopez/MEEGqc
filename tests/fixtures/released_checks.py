"""Checks of a converted output folder against the folder a released version
of MEEGqc wrote (roadmap 2.6b, tests/realdata/test_released_outputs.py),
made apart from ``meg_qc``: pandas, json and configparser only, so that they
do not share a mistake with the conversion's own check.

* :func:`compare_values` pairs every file of the released folder with its
  file in the converted folder by the NAMES alone (a recording's entities
  without ``split`` and with its run's number as a number, ``run-1`` the
  ``run-01`` the conversion names after the raw file; a desc's letters
  without case and underscores, a subject's or a dataset's report under the
  name of its release or today's; the attempt of a GQI file, the modality in
  a report's name or folder), and
  compares every table cell (as the text the file holds), every JSON value
  (NaN equal to NaN), every setting (``output_format`` the target layout's)
  and every other file byte for byte; a report's settings row may name the
  layout. A description MEEGqc did not write itself (the copy of the raw
  dataset's description ancpbids wrote up to 1.2.0, a 0.7.x profile's stub)
  must have become MEEGqc's own; one it wrote, the source's with the
  conversion's GeneratedBy entry. The one-byte stimulus file must be left
  out; a file of a kind no version writes any more must be kept, byte for
  byte, at its place or in ``retired/``.
* :func:`source_holds` says which recordings, metrics and channels a released
  folder holds, from its file names and its STD tables;
  :func:`reports_show` reads the same from the reports today's version made
  of the converted folder: the metric logs (one per subject and modality,
  every metric OK), the subject reports, and what the dataset report counts
  (its STD distributions' recordings and channels, each quality index attempt's
  recordings).
"""
from __future__ import annotations

import configparser
import hashlib
import html as H
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

#: A file name with a ``desc``: entities, desc, suffix, extension.
NAME = re.compile(r"^(?P<ents>(?:[a-zA-Z]+-[a-zA-Z0-9]+_)*)desc-(?P<desc>.+?)_(?P<suf>[a-zA-Z0-9]+)"
                  r"(?P<ext>\.[a-z]+(?:\.gz)?)$")
#: A run's temporary folders: never compared.
_TEMPORARY = (".tmp", "temp")
#: The per-channel tables of each metric, by the letters of their desc, as
#: the metric logs name the metrics.
METRICS = {"stds": "STDs", "ptpsmanual": "PtPsManual", "psds": "PSDs", "ecgs": "ECGs", "eogs": "EOGs",
           "muscle": "Muscle", "head": "Head"}
CODE_URL = "https://github.com/ANCPLabOldenburg/MEEGqc"
_SETTINGS_ROW = "<td class='set-key'>output_format</td><td class='set-val'>{}</td>"


def files(root: Path) -> dict:
    """Every file below ``root`` by its POSIX relpath (temporary folders
    and the operating system's files left out)."""
    out = {}
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or path.name in (".DS_Store", "Thumbs.db"):
            continue
        rel = path.relative_to(root).as_posix()
        if rel.split("/", 1)[0] not in _TEMPORARY:
            out[rel] = path
    return out


def _letters(text: str) -> str:
    return text.replace("_", "").replace("-", "").lower()


def _entities(ents: str) -> str:
    return "_".join(_run_number(e) for e in ents.strip("_").split("_") if e and not e.startswith("split-"))


def _run_number(entity: str) -> str:
    """``run-01`` as ``run-1``: a released version named an EEG recording's results ``run-1`` where its raw file is
    ``run-01``, and the conversion names them as the raw file (since step C, decision 20 item 13)."""
    key, _, value = entity.partition("-")
    return f"run-{int(value)}" if key == "run" and value.isdigit() else entity


def _modality_in(parts) -> str:
    return next((seg for seg in parts if seg in ("meg", "eeg")), "")


def _report_key(parts, name, found):
    subject = next((s for s in parts if s.startswith("sub-")), None)
    if found and "metriclog" in _letters(found.group("desc")):
        return ("metric_log", subject, _modality_in(parts[1:-1]) or "meg", found.group("ext"))
    # A subject's and a dataset's report under its release's name or today's (subjectReport and datasetReport since
    # 3.3c3: the conversion names a released report as today's version names its kind).
    if found and _letters(found.group("desc")) in ("subjectqareport", "subjectreport"):
        return ("subject_report", subject, found.group("suf"))
    low = _letters(name)
    modality = "eeg" if low.endswith("eeg.html") else "meg"
    attempt = re.search(r"attempt_?(\d+)", name, re.I)
    if low.startswith(("qagroupreport", "descdatasetqareport", "descdatasetreport")):
        return ("dataset_qa", modality)
    if low.startswith(("qcgroupreport", "descdatasetqcreport")) and "multi" not in low:
        return ("dataset_qc", attempt.group(1) if attempt else "", modality)
    return None


def _summary_reports_key(parts, name, found):
    if parts[1].startswith("global_quality_index_") and found:
        return ("gqi_recording", parts[1], _entities(found.group("ents")), _letters(found.group("desc")))
    if parts[1] == "group_metrics":
        stem, extension = name.rsplit(".", 1)
        stem, modality = stem.replace("desc-", ""), "meg"
        for suffix in ("_meg", "_eeg"):
            if stem.endswith(suffix):
                stem, modality = stem[:-4], suffix[1:]
        return ("gqi_table", _letters(stem), modality, extension)
    if parts[1] == "config":
        stem = name.rsplit(".", 1)[0].replace("desc-", "").replace("_settings", "")
        return ("gqi_settings", _letters(stem).replace("attempt", ""))
    return None


def key_of(rel: str):
    """What a file is, from its path alone, the same in every release's
    names and in both layouts'."""
    parts = rel.split("/")
    name = parts[-1]
    found = NAME.match(name)
    key = None
    if name == "dataset_description.json" and len(parts) <= 2:
        # The analysis's own: at its top, in calculation/, or both.
        key = ("description",)
    elif name == "profile_manifest.json":
        key = ("manifest",)
    elif parts[0] == "calculation" and found and found.group("ents"):
        key = ("calculation", _entities(found.group("ents")), _letters(found.group("desc")), found.group("suf"),
               found.group("ext"))
    elif parts[0] == "summary_reports" and len(parts) > 2:
        key = _summary_reports_key(parts, name, found)
    elif parts[0] == "config" and found:
        key = ("used_settings", found.group("desc"), found.group("ext"))
    elif parts[0] == "reports":
        key = _report_key(parts, name, found)
    return key or ("same place", rel)


def _equal(a, b, tally: Counter) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(_equal(a[k], b[k], tally) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_equal(x, y, tally) for x, y in zip(a, b))
    tally["json_values"] += 1
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return type(a) is type(b) and a == b


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _settings(path: Path) -> dict:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str
    parser.read_string(Path(path).read_text(encoding="utf-8", errors="replace"))
    out = {s: {k: parser.get(s, k, raw=True) for k in parser.options(s)} for s in parser.sections()}
    out["DEFAULT"] = dict(parser.defaults())
    return out


def _as_list(entries) -> list:
    return [entries] if isinstance(entries, dict) else list(entries or [])


def _description_problems(a: Path, b: Path, context: dict, tally: Counter) -> list:
    """A description: the source's with the conversion's entry when MEEGqc
    wrote it; else MEEGqc's own (its name of the raw dataset, BIDS 1.10.0,
    derivative, the versions that computed it, the raw dataset's DOI)."""
    source, converted = json.loads(a.read_text()), json.loads(b.read_text())
    tally["descriptions"] += 1
    last = converted["GeneratedBy"][-1]
    if last.get("Name") != "MEEGqc" or not str(last.get("Description", "")).startswith("Converted from"):
        return ["its last GeneratedBy entry is not the conversion's"]
    entries = _as_list(source.get("GeneratedBy"))
    if any(e.get("Name") == "MEEGqc" and e.get("Version") for e in entries if isinstance(e, dict)):
        same = {**converted, "GeneratedBy": converted["GeneratedBy"][:-1]} == {**source, "GeneratedBy": entries}
        return [] if same else ["not the source's description with the conversion's entry"]
    raw = context["raw"]
    expected = {"Name": f"MEEGqc quality assessment and control of {raw['Name']}", "BIDSVersion": "1.10.0",
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "MEEGqc", "Version": version, "CodeURL": CODE_URL,
                                 "Description": "Written by this version: calculation."}
                                for version in context["computed_by"]] + [last]}
    doi = str(raw.get("DatasetDOI") or "")
    if doi:
        expected["SourceDatasets"] = [{"DOI": doi if doi.lower().startswith("doi:") else f"doi:{doi}"}]
    return [] if converted == expected else [f"not MEEGqc's own description: {converted}"]


def _table_problems(a: Path, b: Path, tally: Counter) -> list:
    ta = pd.read_csv(a, sep="\t", dtype=str, keep_default_na=False)
    tb = pd.read_csv(b, sep="\t", dtype=str, keep_default_na=False)
    if list(ta.columns) != list(tb.columns) or ta.shape != tb.shape:
        return [f"its columns or shape differ: {ta.shape} and {tb.shape}"]
    same = ta.values == tb.values
    tally["cells"] += same.size
    return [] if same.all() else [f"{int((~same).sum())} cell(s) differ"]


def _settings_problems(a: Path, b: Path, target: str, tally: Counter) -> list:
    before, after = _settings(a), _settings(b)
    section = "GENERAL" if "GENERAL" in after else "DEFAULT"
    said = after.get(section, {}).get("output_format")
    for values in (before, after):
        for keys in values.values():
            keys.pop("output_format", None)
    tally["settings"] += sum(len(keys) for keys in before.values())
    return ([] if said == target else [f"it says output_format = {said}"]) + (
        [] if before == after else ["its settings differ"])


def compare_pair(kind: str, a: Path, b: Path, target: str, context: dict, tally: Counter) -> list:
    """What differs between the source file ``a`` and its converted file ``b``."""
    if kind == "description":
        return _description_problems(a, b, context, tally)
    if kind == "manifest":
        source, converted = json.loads(a.read_text()), json.loads(b.read_text())
        said = converted.pop("output_format", None)
        return ([] if said == target else [f"output_format {said}"]) + (
            [] if _equal(source, converted, tally) else ["its values differ"])
    ext = a.name.rsplit(".", 1)[-1]
    if ext == "tsv":
        return _table_problems(a, b, tally)
    if ext == "json":
        return [] if _equal(json.loads(a.read_text()), json.loads(b.read_text()), tally) else ["its values differ"]
    if kind == "used_settings" and ext == "ini":
        return _settings_problems(a, b, target, tally)
    tally["files_by_bytes"] += 1
    data = a.read_bytes()
    if ext == "html":
        for layout in ("meegqc", "bids"):
            data = data.replace(_SETTINGS_ROW.format(layout).encode(), _SETTINGS_ROW.format(target).encode())
    return [] if _sha256(data) == _sha256(b.read_bytes()) else ["its bytes differ"]


def compare_values(source: Path, converted: Path, target: str, context: dict) -> dict:
    """Every file of the analysis folder ``source`` (a released version's)
    against the converted analysis folder ``converted`` (in ``target``):
    ``problems`` ([] when equal), ``compared`` (counts), the files ``left``
    out, ``kept`` unchanged and ``made`` by the conversion. ``context``:
    ``raw`` (the raw dataset's description) and ``computed_by`` (the
    versions the source's profile manifest names)."""
    src, conv = files(source), files(converted)
    by_key = defaultdict(list)
    for rel in conv:
        by_key[key_of(rel)].append(rel)
    tally, problems, left, kept, used = Counter(), [], [], [], set()
    for rel, path in src.items():
        key = key_of(rel)
        hits = by_key.get(key, [])
        if path.stat().st_size <= 1 and rel.endswith(".tsv"):
            left.append(rel)  # the one-byte stimulus file: nothing to keep
            if hits:
                problems.append(f"{rel}: an empty table was carried over")
            continue
        if not hits:
            place = next((p for p in (f"retired/{rel}", rel) if p in conv
                          and _sha256(conv[p].read_bytes()) == _sha256(path.read_bytes())), None)
            if place is None:
                problems.append(f"{rel}: not in the converted folder")
            else:
                kept.append((rel, place))
                used.add(place)
            continue
        if len(hits) > 1 and key[0] != "description":
            problems.append(f"{rel}: {len(hits)} converted files: {hits}")
            continue
        for hit in hits:
            used.add(hit)
            tally["files"] += 1
            problems += [f"{rel}: {p}" for p in compare_pair(key[0], path, conv[hit], target, context, tally)]
    made = Counter(_made(rel) for rel in conv if rel not in used)
    return {"problems": problems, "compared": dict(tally), "left": left, "kept": kept, "made": dict(made),
            "source_files": len(src), "converted_files": len(conv)}


def _made(rel: str) -> str:
    name = rel.rsplit("/", 1)[-1]
    found = NAME.match(name)
    if "convert-layout" in name:
        return "the conversion's log"
    if found and found.group("suf") in ("channels", "events", "physio", "motion"):
        return f"BIDS {found.group('suf')}"
    if found:
        return f"desc-{re.sub(r'(Mag|Grad|Eeg)$', '', found.group('desc'))}"
    return name


# --------------------------------------------------------------------------- #
# What a released folder holds, and what today's reports show of it
# --------------------------------------------------------------------------- #
def source_holds(source: Path) -> dict:
    """The subjects, recordings (per subject and modality), metrics and
    channels (rows of every STD table) a released analysis folder holds."""
    recordings, metrics, channels = defaultdict(set), defaultdict(set), 0
    for rel, path in files(source).items():
        found = NAME.match(rel.rsplit("/", 1)[-1])
        if not rel.startswith("calculation/") or not found or not found.group("ents"):
            continue
        entities = _entities(found.group("ents"))
        key = f"{entities.split('_')[0][4:]}_{found.group('suf')}"
        recordings[key].add(entities)
        metric = METRICS.get(_letters(found.group("desc")))
        if metric:
            metrics[key].add(metric)
        if _letters(found.group("desc")) == "stds":
            channels += len(pd.read_csv(path, sep="\t", usecols=[0]))
    return {"recordings": sum(len(v) for v in recordings.values()),
            "per_subject": {k: len(v) for k, v in sorted(recordings.items())},
            "metrics": {k: sorted(v) for k, v in sorted(metrics.items())}, "std_channels": channels}


def _page_lines(path: Path) -> list:
    text = path.read_text(errors="replace")
    text = re.sub(r"<script.*?</script>", "", text, flags=re.S)
    text = re.sub(r"<style.*?</style>", "", text, flags=re.S)
    return [line.strip() for line in H.unescape(re.sub(r"<[^>]+>", "\n", text)).splitlines() if line.strip()]


def _specs(path: Path) -> dict:
    """The figure specs a report page holds, by id."""
    text = path.read_text(errors="replace")
    return {m.group(1): json.loads(m.group(2).replace("<\\/", "</"))
            for m in re.finditer(r'<script type="application/json" id="s-(\d+)">(.*?)</script>', text, re.S)}


def _std_counts(path: Path) -> tuple:
    """What the dataset report's STD distributions count: (the most recordings of a channel type, the channel rows
    of every type: each recording's channels), over its tasks."""
    from meg_qc.report.figures.common import decoded

    text = path.read_text(errors="replace")
    specs = _specs(path)
    recordings, channels = 0, 0
    for view in ("recordings", "channels"):
        card = text.split('id="card-std-dist"', 1)[-1].split("</article>", 1)[0]
        ids = re.findall(r'data-v="' + view + r'"[^>]*>\s*<div class="vcell">\s*<div class="plot"[^>]*data-spec="(\d+)"',
                         card)
        for sid in ids:
            groups = [g for g in specs[sid]["sets"][0]["groups"] if g["label"] != "All tasks"]
            n = sum(len(decoded(g["values"])) for g in groups)
            if view == "recordings":
                recordings = max(recordings, n)
            else:
                channels += n
    return recordings, channels


def _attempts(lines) -> list:
    """The GQI attempts the dataset report names, with their recordings, in order: [(attempt, recordings)]."""
    found = {(int(m.group(1)), int(m.group(2))) for line in lines
             for m in re.finditer(r"Attempt (\d+) \((\d+) recordings?\)", line)}
    return sorted(found)


def reports_show(analysis: Path, holds: dict) -> dict:
    """What today's reports of the converted analysis folder show, and
    ``problems`` where it is not what the released folder holds
    (:func:`source_holds`)."""
    shown = {"metric_logs": {}, "subject_reports": [], "dataset": None}
    for log in sorted(Path(analysis).glob("reports/sub-*/*/sub-*_desc-MetricLog_*.json")):
        data = json.loads(log.read_text())
        key = f"{data['subject']}_{log.parent.name}"
        entries = [e for e in data["metrics"] if e["metric"] in METRICS.values()]
        held = holds["metrics"].get(key, [])
        # A metric shown OK is one the source holds a per-channel table of; a
        # warning is right only for one it holds none of (no EOG blinks found).
        shown["metric_logs"][key] = {
            "recordings": len({e["run"] for e in data["metrics"]}),
            "metrics": sorted({e["metric"] for e in entries if e["status"] == "OK"}),
            "not_ok": [f"{e['run']} {e['metric']}: {e['status']}" for e in entries
                       if e["status"] != "OK" and e["metric"] in held],
            "warned": sorted({e["metric"] for e in entries if e["status"] != "OK" and e["metric"] not in held})}
    shown["subject_reports"] = sorted(p.relative_to(analysis).as_posix() for p in
                                      Path(analysis).glob("reports/sub-*/*/sub-*_desc-subjectReport_*.html"))
    pages = sorted((Path(analysis) / "reports").glob("desc-datasetReport_*.html"), key=lambda p: p.stat().st_mtime)
    if pages:
        shown["dataset"] = {"std": _std_counts(pages[-1]), "attempts": _attempts(_page_lines(pages[-1]))}
    problems = []
    if sorted(shown["metric_logs"]) != sorted(holds["per_subject"]):
        problems.append(f"metric logs of {sorted(shown['metric_logs'])}, the source has {sorted(holds['per_subject'])}")
    for key, log in shown["metric_logs"].items():
        if log["recordings"] != holds["per_subject"].get(key):
            problems.append(f"{key}: {log['recordings']} recording(s), the source {holds['per_subject'].get(key)}")
        if log["metrics"] != holds["metrics"].get(key):
            problems.append(f"{key}: metrics {log['metrics']}, the source {holds['metrics'].get(key)}")
        problems += [f"{key}: {line}" for line in log["not_ok"]]
    if len(shown["subject_reports"]) != len(holds["per_subject"]):
        problems.append(f"{len(shown['subject_reports'])} subject report(s) for {len(holds['per_subject'])}")
    # The dataset report (QA and QC in one): its STD distributions count the recordings and every recording's
    # channels of their modality (EEG's too: the QC report said N channels=0 for an EEG dataset up to M3.0b item
    # 11), and its quality index names each attempt's recordings.
    dataset = shown.get("dataset") or {"std": None, "attempts": []}
    if dataset["std"] != (holds["recordings"], holds["std_channels"]):
        problems.append(f"the dataset report's STD counts {dataset['std']}, the source {holds['recordings']} "
                        f"recording(s), {holds['std_channels']} channels")
    if not dataset["attempts"] or dataset["attempts"][-1][1] != holds["recordings"]:
        problems.append(f"the dataset report's quality index attempts {dataset['attempts']}, the source "
                        f"{holds['recordings']} recording(s)")
    shown["problems"] = problems
    return shown
