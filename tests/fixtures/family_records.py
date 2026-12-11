"""GQI 2's family measures record of one recording, in the shape the
calculation writes it (meg_qc.calculation.gqi2.measures: its lists of channel
names, lost segments and intervals included), for the tests of what reads it:
meg_qc.gqi2_reading and the summaries' GQI 2 block (meg_qc.summary_gqi2).
"""
from __future__ import annotations

from meg_qc.calculation.gqi2 import definitions as D


def _families(modality: str, share: float, types) -> dict:
    return {
        "channels": {"status": "measured", "value": share, "types": {t: {
            "n_channels": 10, "flat": ["A"], "stuck": [], "unusually_variable": [], "percent_flat": 10.0,
            "percent_unusually_variable": 0.0, "percent": share} for t in types}},
        "segments": {"status": "measured", "value": 5.0, "segment_length_s": 2.0, "lost": [3],
                     "types": {t: {"n_segments": 20, "percent": 5.0, "percent_jump": 5.0, "lost": [3]} for t in types}},
        "line_noise": {"status": "measured", "value": 12.5, "measures": {"line_noise": 12.5, "line_noise_extent": 40.0},
                       "line_frequency": 50.0, "frequencies": [50.0, 100.0], "other_peaks": {t: [10.0] for t in types},
                       "types": {t: {"level_db": 12.5, "extent_percent": 40.0, "frequencies_db": {"50": 12.5},
                                     "chpi_db": {}, "channels_above": ["A"]} for t in types}},
        "cardiac": {"status": "measured", "value": 3.0, "reference_source": "megnet", "synthetic": True,
                    "n_events": 50, "band_hz": [5.0, 35.0], "types": {t: {"percent": 3.0} for t in types}},
        "ocular": {"status": "missing", "value": None, "why": "the EOG measure found no reference events"},
        "muscle": {"status": "measured", "value": 1.0, "seconds": 0.4, "intervals_s": [[1.0, 1.4]]},
        "head_motion": ({"status": "missing", "value": None,
                         "why": "the head motion measure is off ([GENERAL] Head = False)"} if modality == "meg"
                        else {"status": "not_applicable", "value": None, "why": "head motion is a MEG family"}),
    }


def record(modality: str = "meg", share: float = 2.0) -> dict:
    """A family measures record of a ``modality`` recording whose Channels
    family is ``share`` percent; Cardiac measured from MEGnet's reference,
    Ocular missing, Head motion off (MEG) or not applicable (EEG)."""
    types = ("mag", "grad") if modality == "meg" else ("eeg",)
    families = _families(modality, share, types)
    for family, found in families.items():
        found.setdefault("measures", {m: found["value"] for m in D.SCORED[family]})
        found["unit"] = D.UNITS[D.SCORED[family][0]]
    return {"description": "...", "meegqc_version": "1.3.0.dev", "measures_version": D.MEASURES_VERSION,
            "modality": modality, "channel_types": list(types), "definition": list(D.DEFINITION[modality]),
            "duration_s": 40.0, "settings": {"channel_outlier_k": 5.0, "environmental_frequencies": [16.7]},
            "families": families, "usable": {"percent_time": 91.0, "percent_channels": 90.0, "n_channels": 20,
                                             "duration_s": 40.0}}
