"""GQI 2's scoring (plan 9.6c; meg_qc.calculation.gqi2.scoring) and its
settings: anchors linear between, floored at 1; the weighted geometric mean;
the groups; a missing family at its typical score with a range, or left out;
the standard definition and a custom one beside it; the anchors file."""
from __future__ import annotations

import configparser
import copy
import math

import pytest

from meg_qc.calculation import settings_reading
from meg_qc.calculation.gqi2 import definitions as D
from meg_qc.calculation.gqi2 import scoring as S

#: An anchors file of round numbers, so that every score can be worked out by hand.
ANCHORS = {
    "gqi_version": 2, "measures_version": 1, "provisional": True, "origin": {"how": "a test"},
    "modalities": {
        modality: {
            "anchors": {m: {"good": 0.0, "bad": 100.0 if m == "line_noise_extent" else 20.0}
                        for f in families for m in D.SCORED[f]},
            "families": {f: {"typical": 80.0, "p5": 50.0, "p95": 95.0} for f in families},
        } for modality, families in D.DEFINITION.items()
    },
}


def record(modality="meg", **values):
    """A family measures record: every family measured at ``values`` (a
    family name to its value; 0 by default), line noise's extent 0."""
    families = {}
    for family in D.DEFINITION[modality]:
        value = values.get(family, 0.0)
        measures = {m: (value if m == family else 0.0) for m in D.SCORED[family]}
        families[family] = {"status": D.MEASURED if value is not None else D.MISSING, "value": value,
                            "measures": measures if value is not None else {m: None for m in D.SCORED[family]}}
    return {"modality": modality, "measures_version": 1, "meegqc_version": "x", "families": families,
            "usable": {"percent_time": 90.0}}


def test_a_measure_scores_100_at_its_good_anchor_1_at_its_bad_and_linear_between():
    assert S.measure_score(0.0, 0.0, 20.0) == 100.0
    assert S.measure_score(-3.0, 0.0, 20.0) == 100.0          # better than good: clipped
    assert S.measure_score(5.0, 0.0, 20.0) == pytest.approx(75.0)
    assert S.measure_score(10.0, 0.0, 20.0) == pytest.approx(50.0)
    assert S.measure_score(19.9, 0.0, 20.0) == pytest.approx(1.0)  # 0.5 floored at 1
    assert S.measure_score(20.0, 0.0, 20.0) == 1.0
    assert S.measure_score(400.0, 0.0, 20.0) == 1.0
    assert S.measure_score(12.0, 10.0, 20.0) == pytest.approx(80.0)
    assert S.measure_score(None, 0.0, 20.0) is None
    assert S.measure_score(float("nan"), 0.0, 20.0) is None


def test_the_geometric_mean_is_weighted_and_a_collapsed_family_drags_it_down():
    # The plan's example: six families at 90 and one at 1.
    scores = {f"f{k}": 90.0 for k in range(6)}
    scores["f6"] = 1.0
    weights = {name: 1.0 for name in scores}
    assert S.geometric_mean(scores, weights) == pytest.approx(math.exp((6 * math.log(90)) / 7), rel=1e-12)
    assert round(S.geometric_mean(scores, weights)) == 47
    assert S.geometric_mean({"a": 80.0, "b": 20.0}, {"a": 3.0, "b": 1.0}) == pytest.approx(80 ** 0.75 * 20 ** 0.25)
    assert S.geometric_mean({}, {}) is None
    assert S.geometric_mean({"a": 50.0}, {"a": 0.0}) is None


def test_line_noise_scores_the_geometric_mean_of_its_level_and_its_extent():
    anchors = ANCHORS["modalities"]["meg"]["anchors"]
    measures = {"line_noise": 10.0, "line_noise_extent": 75.0}          # 50 and 25
    assert S.family_score(measures, "line_noise", anchors) == pytest.approx(math.sqrt(50 * 25))
    assert S.family_score({"line_noise": 10.0}, "line_noise", anchors) is None


def test_the_worked_example_of_the_plan():
    """9.6c: Channels 95, Segments 85, Line noise 60, Cardiac 80, Ocular 70,
    Muscle 90, head motion not measured (typical 75, 40 to 95): GQI 78, range
    72 to 81; Signal integrity 79, Physiological artifacts 78."""
    anchors = copy.deepcopy(ANCHORS)
    meg = anchors["modalities"]["meg"]
    meg["anchors"] = {m: {"good": 0.0, "bad": 100.0} for m in meg["anchors"]}
    meg["families"]["head_motion"] = {"typical": 75.0, "p5": 40.0, "p95": 95.0}
    values = {"channels": 5.0, "segments": 15.0, "line_noise": 40.0, "cardiac": 20.0, "ocular": 30.0,
              "muscle": 10.0, "head_motion": None}
    rec = record(**values)
    rec["families"]["line_noise"]["measures"] = {"line_noise": 40.0, "line_noise_extent": 40.0}
    out = S.score(rec, S.definition_of("meg", anchors_file=anchors))
    assert round(out["GQI"]) == 78 and [round(x) for x in out["range"]] == [72, 81]
    assert round(out["groups"]["signal_integrity"]["score"]) == 79
    assert round(out["groups"]["physiological_artifacts"]["score"]) == 78
    assert out["missing"] == ["head_motion"] and out["families"]["head_motion"]["status"] == D.MISSING


def test_every_family_scored_gives_no_range_and_ignore_scales_the_weights_up():
    rec = record(channels=10.0)                  # channels 50, every other 100
    out = S.score(rec, S.definition_of("meg", anchors_file=ANCHORS))
    assert out["GQI"] == pytest.approx(round(50 ** (1 / 7) * 100 ** (6 / 7), 2))
    assert out["range"] == [out["GQI"], out["GQI"]] and out["missing"] == []
    rec = record(channels=10.0, cardiac=None)
    typical = S.score(rec, S.definition_of("meg", anchors_file=ANCHORS))
    assert typical["GQI"] == pytest.approx(round(50 ** (1 / 7) * 80 ** (1 / 7) * 100 ** (5 / 7), 2))
    assert typical["range"] == [pytest.approx(round(50 ** (1 / 7) * 50 ** (1 / 7) * 100 ** (5 / 7), 2)),
                                pytest.approx(round(50 ** (1 / 7) * 95 ** (1 / 7) * 100 ** (5 / 7), 2))]
    ignored = S.score(rec, S.definition_of("meg", {"missing": "ignore", "weights": {f: 1.0 for f in D.FAMILIES}},
                                           standard=False, anchors_file=ANCHORS))
    assert ignored["GQI"] == pytest.approx(round(50 ** (1 / 6) * 100 ** (5 / 6), 2))
    assert ignored["range"] == [ignored["GQI"], ignored["GQI"]]
    assert ignored["custom_because"] == ["missing = ignore"] and not ignored["standard"]


def test_eeg_has_no_head_motion_family_neither_scored_nor_missing():
    out = S.score(record("eeg"), S.definition_of("eeg", anchors_file=ANCHORS))
    assert "head_motion" not in out["families"] and out["missing"] == [] and out["GQI"] == 100.0
    assert set(out["groups"]["physiological_artifacts"]) == {"score", "low", "high", "missing"}


def test_a_synthetic_reference_is_left_out_only_when_the_settings_say_so():
    rec = record(cardiac=10.0)
    rec["families"]["cardiac"]["synthetic"] = True
    standard = S.score(rec, S.definition_of("meg", anchors_file=ANCHORS))
    assert standard["families"]["cardiac"]["status"] == D.MEASURED and standard["families"]["cardiac"]["score"] == 50
    settings = {"exclude_synthetic_references": True, "weights": {f: 1.0 for f in D.FAMILIES}}
    custom = S.score(rec, S.definition_of("meg", settings, standard=False, anchors_file=ANCHORS))
    assert custom["families"]["cardiac"]["status"] == D.LEFT_OUT and custom["families"]["cardiac"]["score"] is None
    assert custom["missing"] == ["cardiac"] and custom["range"][0] < custom["GQI"] < custom["range"][1]
    assert S.status_of(None, False) == D.MISSING and S.status_of({"status": D.MEASURED}, True) == D.MEASURED


def test_settings_that_change_the_definition_make_a_custom_gqi_beside_the_standard():
    settings = settings_reading.gqi2_settings({})
    assert S.why_custom(settings) == () and S.why_custom(None) == ()
    out = S.score_recording(record(channels=10.0), settings, anchors_file=ANCHORS)
    assert out["custom"] is None and out["standard"]["standard"] and out["anchors"]["provisional"]
    settings["weights"]["channels"] = 3.0
    settings["anchors"]["channels"]["bad"] = 40.0
    settings["anchors"]["head_motion"]["good"] = 1.0
    out = S.score_recording(record(channels=10.0), settings, anchors_file=ANCHORS)
    assert out["custom"]["custom_because"] == ["weights other than equal", "bad_channels", "good_head_motion"]
    assert out["standard"]["families"]["channels"]["score"] == 50.0
    assert out["custom"]["families"]["channels"]["score"] == 75.0
    # weight 3 of 9 on 75, 6 of 9 on 100
    assert out["custom"]["GQI"] == pytest.approx(round(75 ** (3 / 9) * 100 ** (6 / 9), 2))
    # Equal weights other than 1 are the standard's.
    assert S.why_custom({"weights": {f: 2.0 for f in D.FAMILIES}}) == ()
    eeg = S.score_recording(record("eeg"), settings, anchors_file=ANCHORS)
    assert "head_motion" not in eeg["custom"]["families"]
    assert S.rescore([record(), record("eeg")], anchors_file=ANCHORS)[1]["standard"]["GQI"] == 100.0


def test_the_package_anchors_file_holds_every_measure_and_family_of_each_modality():
    found = S.standard_anchors()
    assert found["gqi_version"] == D.GQI_VERSION and found["measures_version"] == D.MEASURES_VERSION
    assert {"how", "datasets", "recordings", "meegqc_version", "date"} <= set(found["origin"])
    for modality, families in D.DEFINITION.items():
        block = found["modalities"][modality]
        assert set(block["families"]) == set(families)
        assert set(block["anchors"]) == {m for f in families for m in D.SCORED[f]}
        for ends in block["anchors"].values():
            assert ends["good"] < ends["bad"]
        for typical in block["families"].values():
            assert 1.0 <= typical["p5"] <= typical["typical"] <= typical["p95"] <= 100.0


def _section(text: str):
    config = settings_reading._SettingsFile()
    config.read_string("[GlobalQualityIndex]\n" + text)
    return config["GlobalQualityIndex"]


def test_the_gqi2_settings_are_read_with_their_defaults_and_refused_with_a_sentence():
    settings = settings_reading.gqi2_settings(_section(""))
    assert settings["version"] == 1 and settings["missing"] == "typical"
    assert settings["weights"] == {f: 1.0 for f in D.FAMILIES}
    assert all(ends == {"good": None, "bad": None} for ends in settings["anchors"].values())
    assert settings["measures"] == {k: v for k, v in D.MEASURE_SETTINGS.items()}
    read = settings_reading.gqi2_settings(_section(
        "version = 2\nmissing = IGNORE\nweight_muscle = 0.5\ngood_segments = 1\nbad_segments = 30\n"
        "environmental_frequencies = 16.7, 25\nchannel_outlier_k = 4\nexclude_synthetic_references = True\n"))
    assert read["version"] == 2 and read["missing"] == "ignore" and read["weights"]["muscle"] == 0.5
    assert read["anchors"]["segments"] == {"good": 1.0, "bad": 30.0}
    assert read["measures"]["environmental_frequencies"] == (16.7, 25.0)
    assert read["measures"]["channel_outlier_k"] == 4.0 and read["exclude_synthetic_references"] is True
    for text, said in (("version = 3", "[GlobalQualityIndex] version = 3: it must be 1 or 2"),
                       ("missing = zero", "missing = zero: it must be typical or ignore"),
                       ("weight_channels = -1", "weight_channels = -1: it must be a number from 0 to inf"),
                       ("good_cardiac = 5\nbad_cardiac = 5", "bad_cardiac = 5: it must differ from good_cardiac"),
                       ("environmental_frequencies = 50, -3", "it must be positive frequencies in hertz"),
                       ("segment_channel_share = 120", "segment_channel_share = 120: it must be a number from"),
                       ("jump_ratio = many", "jump_ratio = many: it must be a number"),
                       ("\n".join(f"weight_{f} = 0" for f in D.FAMILIES), "the weights cannot all be 0")):
        with pytest.raises(settings_reading.SettingError) as err:
            settings_reading.gqi2_settings(_section(text))
        assert said in str(err.value), (text, str(err.value))


def test_the_package_settings_hold_every_gqi2_setting_with_its_description():
    config = configparser.ConfigParser()
    config.read(settings_reading.os.path.join(settings_reading.os.path.dirname(settings_reading.__file__), "..",
                                              "settings", "settings.ini"))
    section = config["GlobalQualityIndex"]
    keys = {"version", "missing"} | {f"weight_{f}" for f in D.FAMILIES} | set(D.MEASURE_SETTINGS)
    keys |= {f"{end}_{m}" for m in D.MEASURES for end in ("good", "bad")}
    assert keys <= set(section)
    params = settings_reading.get_all_config_params(settings_reading.os.path.join(
        settings_reading.os.path.dirname(settings_reading.__file__), "..", "settings", "settings.ini"))
    assert params["GQI2"] == settings_reading.gqi2_settings(_section(""))


def test_a_family_said_measured_without_its_measures_is_missing():
    rec = record()
    rec["families"]["muscle"]["measures"] = {"muscle": None}
    out = S.score(rec, S.definition_of("meg", anchors_file=ANCHORS))
    assert out["families"]["muscle"]["status"] == D.MISSING and out["missing"] == ["muscle"]


def test_a_recording_is_scored_by_its_modality_s_anchors_from_the_anchors_file_given():
    anchors = copy.deepcopy(ANCHORS)
    anchors["modalities"]["eeg"]["anchors"]["channels"]["bad"] = 10.0
    eeg = record("eeg", channels=5.0)
    # EEG's bad anchor (10: 50), not MEG's nor the package file's (20: 75).
    assert S.score_recording(eeg, anchors_file=anchors)["standard"]["families"]["channels"]["score"] == 50.0
    settings = settings_reading.gqi2_settings({})
    settings["missing"] = "ignore"
    assert S.score_recording(eeg, settings, anchors_file=anchors)["custom"]["families"]["channels"]["score"] == 50.0
    assert S.rescore([eeg], anchors_file=anchors)[0]["standard"]["families"]["channels"]["score"] == 50.0
