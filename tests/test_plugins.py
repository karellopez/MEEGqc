"""The plugin system: discovery, settings, installer commands, references.

Uses a fake plugin registered through a fake entry point, so it runs without
any plugin installed (and with MEGnet installed, which these tests ignore).
"""
from __future__ import annotations

import configparser
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from meg_qc.outputs import Analysis
from meg_qc.plugins import api, cli, manage, registry
from meg_qc.plugins.api import Plugin, ReferenceResult, ReferenceSignal

FAKE_SETTINGS = """[FAKEREF]
#ecg (str) - How the ECG metric uses it. Default: always
ecg = always
#eog (str) - How the EOG metric uses it. Default: off
eog = off
ecg_lowpass_h_freq = 30
threshold = 0.5
"""


class FakeProvider:
    def __init__(self, why=None, fail=False, n=50):
        self.why, self.fail, self.n = why, fail, n

    def applies_to(self, raw, params):
        return self.why

    def compute(self, raw, params, *, data_path, work_dir):
        if self.fail:
            raise RuntimeError("boom")
        return ReferenceResult("ok", ecg=ReferenceSignal(np.arange(self.n, dtype=float), [3], [0.97]))


def fake_plugin(**changes) -> Plugin:
    values = dict(name="fakeref", label="FakeRef", version="1.0", summary="A test plugin.",
                  settings_section="FAKEREF", default_settings=FAKE_SETTINGS,
                  parse_settings=lambda s: {"threshold": float(s["threshold"])},
                  reference_provider=FakeProvider())
    values.update(changes)
    return Plugin(**values)


class FakeEntryPoint:
    def __init__(self, name, factory, package="meegqc-fakeref"):
        self.name = name
        self._factory = factory
        self.dist = SimpleNamespace(metadata={"Name": package}, version="1.0")

    def load(self):
        return self._factory


@pytest.fixture
def installed(monkeypatch):
    """Install fake entry points; returns a function taking (name, factory) pairs.
    The plugins that are part of MEEGqc (MEGnet) count as not installed unless
    ``built_in=True``, whatever this environment has."""
    def _install(*eps, built_in=False):
        monkeypatch.setattr(registry.metadata, "entry_points",
                            lambda group=None: [FakeEntryPoint(n, f) for n, f in eps])
        monkeypatch.setattr(registry, "requirements_installed", lambda item: built_in)
        registry.discover(refresh=True)
    monkeypatch.delenv("MEEGQC_PLUGINS", raising=False)
    yield _install
    registry._FOUND = None


# ── discovery ─────────────────────────────────────────────────────────────

def test_a_plugin_is_found_and_loaded(installed):
    installed(("fakeref", fake_plugin))
    (found,) = registry.discover()
    assert found.plugin.name == "fakeref" and found.package == "meegqc-fakeref"
    assert registry.find("fakeref").label == "FakeRef"
    assert [p.name for p in registry.reference_providers()] == ["fakeref"]


@pytest.mark.parametrize("factory, error", [
    (lambda: fake_plugin(api_version=99), "written for plugin API 99"),
    (lambda: fake_plugin(name="Bad-Name"), "invalid name"),
    (lambda: fake_plugin(name="recorded"), "reserved for MEEGqc's own references"),
    (lambda: fake_plugin(default_settings="[OTHER]\nx = 1\n"), "do not start a [FAKEREF] section"),
    (lambda: "not a plugin", "did not return"),
    (lambda: 1 / 0, "ZeroDivisionError"),
])
def test_a_broken_plugin_is_listed_with_the_reason_and_never_loaded(installed, factory, error):
    installed(("broken", factory))
    (found,) = registry.discover()
    assert found.plugin is None and error in found.error
    assert registry.plugins() == []


def test_two_plugins_cannot_share_a_name(installed):
    installed(("a", fake_plugin), ("b", fake_plugin))
    found = registry.discover()
    assert [f.plugin is not None for f in found] == [True, False]
    assert "already named" in found[1].error


def test_plugins_can_be_switched_off(installed, monkeypatch):
    installed(("fakeref", fake_plugin))
    monkeypatch.setenv("MEEGQC_PLUGINS", "0")
    assert registry.discover(refresh=True) == []


# ── settings ──────────────────────────────────────────────────────────────

def test_a_plugins_section_joins_the_settings_once(installed):
    installed(("fakeref", fake_plugin))
    text = registry.with_plugin_sections("[GENERAL]\nSTD = True\n")
    assert text.count("[FAKEREF]") == 1 and "#ecg (str)" in text
    assert registry.with_plugin_sections(text) == text


def test_the_users_values_override_the_plugins_defaults(installed):
    installed(("fakeref", fake_plugin))
    cfg = configparser.ConfigParser()
    cfg.read_string("[FAKEREF]\nthreshold = 0.8\n")
    run = registry.settings_for_run(cfg)["fakeref"]
    assert run["params"] == {"threshold": 0.8}
    assert run["section"]["ecg"] == "always"             # default kept


def test_a_plugin_whose_settings_cannot_be_read_does_not_run(installed, capsys):
    installed(("fakeref", fake_plugin))
    cfg = configparser.ConfigParser()
    cfg.read_string("[FAKEREF]\nthreshold = high\n")
    assert registry.settings_for_run(cfg) == {}
    assert "it will not run" in capsys.readouterr().out


@pytest.mark.parametrize("value, use", [("always", "always"), (" Fallback ", "fallback"),
                                        ("off", "off")])
def test_reference_use(value, use):
    assert api.reference_use({"ecg": value}, "ECG") == use


def test_a_missing_use_is_off():
    assert api.reference_use({}, "ECG") == "off"


@pytest.mark.parametrize("value", ["independent", "both", "nonsense", ""])
def test_any_other_use_is_refused_with_the_three(value):
    with pytest.raises(ValueError, match="it must be off, fallback or always"):
        api.reference_use({"ecg": value}, "ECG")


def test_a_plugin_with_an_old_use_does_not_run_and_says_why(installed, capsys):
    installed(("fakeref", fake_plugin))
    cfg = configparser.ConfigParser()
    cfg.read_string("[FAKEREF]\necg = independent\n")
    assert registry.settings_for_run(cfg) == {}
    out = capsys.readouterr().out
    assert "ecg = independent: it must be off, fallback or always" in out and "it will not run" in out


def test_reference_lowpass():
    assert api.reference_lowpass({"eog_lowpass_h_freq": "20"}, "EOG") == 20.0
    assert api.reference_lowpass({"eog_lowpass_h_freq": "x"}, "EOG") == 0.0
    assert api.reference_lowpass({}, "EOG") == 0.0


# ── references for one recording ──────────────────────────────────────────

#: Where a plugin's working folder goes in these tests (.tmp/<plugin>_cache).
_REFS = Analysis(root=Path("/tmp/meegqc_refs_test"), source=Path("/tmp/meegqc_refs_test"),
                 dataset=Path("/tmp"))


def _references(installed, provider, *, run_eog=True, loads=None):
    from meg_qc.calculation.references import prepare_references
    installed(("fakeref", lambda: fake_plugin(reference_provider=provider)))
    raw = SimpleNamespace(n_times=100, info={})

    def load():
        if loads is not None:
            loads.append(1)
        return raw, lambda: "rec.fif"
    return prepare_references(registry.settings_for_run(None),
                              run_ecg=True, run_eog=run_eog, analysis=_REFS,
                              load_recording=load)


def test_a_reference_is_computed_only_when_needed_and_once(installed):
    loads = []
    (ref,) = _references(installed, FakeProvider(), loads=loads)
    assert ref.status == "not run" and not ref.computed and ref.signal("ECG") is None
    assert loads == []
    ref.ensure()
    ref.ensure()
    assert ref.status == "ok" and loads == [1]
    assert ref.seconds >= 0 and ref.started > 0


def test_a_reference_is_stretched_to_the_recording(installed):
    (ref,) = _references(installed, FakeProvider())
    ref.ensure()
    assert ref.status == "ok" and ref.method == "correlation_fakeref"
    sig = ref.signal("ECG")
    assert sig.signal.shape == (100,) and sig.component_ids == [3]
    assert ref.beside("ECG") and ref.stands_in("ECG") and not ref.requested("EOG")
    assert ref.channel_name("ECG") == "FakeRef_ECG"


def test_a_reference_that_does_not_apply_says_why(installed, capsys):
    (ref,) = _references(installed, FakeProvider(why="needs at least 105 s"))
    ref.ensure()
    assert ref.status == "skipped" and ref.signal("ECG") is None
    assert "FakeRef skipped - needs at least 105 s" in capsys.readouterr().out


def test_a_failing_reference_does_not_stop_the_recording(installed):
    (ref,) = _references(installed, FakeProvider(fail=True))
    ref.ensure()
    assert ref.status == "failed" and "boom" in ref.reason


def test_a_recording_that_cannot_be_read_fails_only_the_plugin(installed, capsys):
    from meg_qc.calculation.references import prepare_references
    installed(("fakeref", fake_plugin))

    def unreadable():
        raise OSError("disk full")
    (ref,) = prepare_references(registry.settings_for_run(None), run_ecg=True, run_eog=True,
                                analysis=_REFS, load_recording=unreadable)
    ref.ensure()
    assert ref.status == "failed" and "disk full" in ref.reason
    assert "FakeRef failed - the recording could not be read" in capsys.readouterr().out


def test_the_recording_file_is_written_only_for_a_plugin_that_runs(installed):
    from meg_qc.calculation.references import prepare_references
    installed(("fakeref", lambda: fake_plugin(reference_provider=FakeProvider(why="no MEG"))))
    asked = []
    raw = SimpleNamespace(n_times=100, info={})
    (ref,) = prepare_references(registry.settings_for_run(None), run_ecg=True, run_eog=True,
                                analysis=_REFS,
                                load_recording=lambda: (raw, lambda: asked.append(1) or "rec.fif"))
    ref.ensure()
    assert asked == []


def test_a_reference_nobody_asked_for_is_not_computed(installed, monkeypatch):
    settings = FAKE_SETTINGS.replace("ecg = always", "ecg = off")
    from meg_qc.calculation.references import prepare_references
    installed(("fakeref", lambda: fake_plugin(default_settings=settings)))
    loads = []
    refs = prepare_references(registry.settings_for_run(None), run_ecg=True,
                              run_eog=True, analysis=_REFS,
                              load_recording=lambda: loads.append(1))
    assert refs == [] and loads == []


# ── installing ────────────────────────────────────────────────────────────

def test_a_catalog_name_installs_its_package():
    """MEGnet is part of MEEGqc: installing it installs what it needs."""
    assert manage.resolve_spec("megnet") == ["megnet-neuro>=0.3.6,<=0.3.6"]
    assert manage.resolve_spec("./my-plugin") == ["./my-plugin"]


def test_pip_is_used_when_the_environment_has_it(monkeypatch):
    monkeypatch.setattr(manage, "_installation", lambda: None)
    monkeypatch.setattr(manage, "_has_pip", lambda: True)
    assert manage.installer_command("install", "pkg") == [sys.executable, "-m", "pip", "install", "pkg"]
    assert manage.installer_command("uninstall", "pkg")[-2:] == ["-y", "pkg"]


def test_uv_installs_into_this_python_when_there_is_no_pip(monkeypatch):
    monkeypatch.setattr(manage, "_installation", lambda: None)
    monkeypatch.setattr(manage, "_has_pip", lambda: False)
    monkeypatch.setattr(manage, "_uv", lambda: "/bin/uv")
    assert manage.installer_command("install", "pkg", upgrade=True) == [
        "/bin/uv", "pip", "install", "--python", sys.executable, "--upgrade", "pkg"]


def test_without_pip_or_uv_the_reason_is_given(monkeypatch):
    monkeypatch.setattr(manage, "_installation", lambda: None)
    monkeypatch.setattr(manage, "_has_pip", lambda: False)
    monkeypatch.setattr(manage, "_uv", lambda: None)
    with pytest.raises(manage.InstallError, match="neither pip nor uv"):
        manage.installer_command("install", "pkg")


def _installer_installation(tmp_path, monkeypatch):
    """An installation made by the MEEGqc installer, around this Python."""
    import json
    from meg_qc.miscellaneous.GUI import updater

    uv = tmp_path / "MEEGqc" / "uv" / "uv"
    uv.parent.mkdir(parents=True)
    uv.write_text("")
    manifest = tmp_path / "MEEGqc" / "installation.json"
    manifest.write_text(json.dumps({
        "environment": sys.prefix,
        "uv": {"version": "0.13.1", "executable": str(uv)},
        "uv_environment": {"UV_NO_CONFIG": "1", "UV_CACHE_DIR": "/install/cache"},
    }), encoding="utf-8")
    installation = updater.Installation(manifest=manifest, uv=uv)
    monkeypatch.setattr(manage, "_installation", lambda: installation)
    # Pip is there (the installer seeds it) and must not be what runs.
    monkeypatch.setattr(manage, "_has_pip", lambda: True)
    return installation


def test_an_installer_installation_installs_plugins_through_its_own_uv(tmp_path, monkeypatch):
    """As its updates do: nothing lands outside the install folder, and the
    user's pip or uv settings do not apply."""
    installation = _installer_installation(tmp_path, monkeypatch)
    assert manage.installer_command("install", "pkg", upgrade=True) == [
        str(installation.uv), "pip", "install", "--python", sys.executable,
        "--compile-bytecode", "--upgrade", "pkg"]
    assert manage.installer_command("uninstall", "pkg") == [
        str(installation.uv), "pip", "uninstall", "--python", sys.executable, "pkg"]


def test_the_installers_uv_runs_with_the_installers_settings(tmp_path, monkeypatch):
    installation = _installer_installation(tmp_path, monkeypatch)
    monkeypatch.setenv("UV_INDEX_URL", "http://elsewhere")
    monkeypatch.setenv("UV_CACHE_DIR", "/mine")
    calls = []

    def stream(cmd, env, echo):
        calls.append(env)
        return 1   # fails: tried once more with the system's certificates

    monkeypatch.setattr(manage, "_stream", stream)
    cmd = manage.installer_command("install", "pkg")
    assert manage.run(cmd, echo=lambda line: None) == 1
    assert len(calls) == 2
    for env in calls:
        assert env["UV_CACHE_DIR"] == "/install/cache" and env["UV_NO_CONFIG"] == "1"
        assert "UV_INDEX_URL" not in env
    assert "UV_SYSTEM_CERTS" not in calls[0] and calls[1]["UV_SYSTEM_CERTS"] == "1"

    calls.clear()
    assert manage.run([str(installation.uv), "pip", "uninstall", "pkg"],
                      echo=lambda line: None) == 1
    assert len(calls) == 1, "removing is not a download: no second try"


def test_the_cli_lists_installed_and_available_plugins(installed, capsys):
    installed(("fakeref", fake_plugin), ("broken", lambda: 1 / 0))
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    assert "fakeref      FakeRef 1.0" in out
    assert "broken       NOT LOADED" in out
    assert "megnet       MEGnet" in out          # from the catalog


def test_the_cli_describes_one_plugin(installed, capsys):
    installed(("fakeref", fake_plugin))
    assert cli.main(["info", "fakeref"]) == 0
    out = capsys.readouterr().out
    assert "section [FAKEREF]" in out and "ECG/EOG reference signals" in out
    assert cli.main(["info", "nothing-like-this"]) == 1


def test_an_older_section_of_a_plugin_is_completed_with_its_defaults(installed):
    """An old [MEGNET] without ecg/eog: the saved copy shows what the run used."""
    installed(("fakeref", fake_plugin))
    text = "[GENERAL]\nSTD = True\n\n[FAKEREF]\n# mine\nthreshold = 0.7\n\n[EEG]\nmontage = auto\n"
    out = registry.with_plugin_sections(text)
    cfg = configparser.ConfigParser()
    cfg.read_string(out)
    assert dict(cfg["FAKEREF"]) == {"threshold": "0.7", "ecg": "always", "eog": "off",
                                    "ecg_lowpass_h_freq": "30"}
    assert "# mine" in out and cfg["EEG"]["montage"] == "auto"
    assert registry.with_plugin_sections(out) == out


def test_settings_this_meegqc_does_not_read_are_named(installed, tmp_path, capsys):
    from pathlib import Path
    import meg_qc
    from meg_qc.calculation.settings_reading import get_all_config_params
    installed()
    ini = tmp_path / "settings.ini"
    text = (Path(meg_qc.__file__).parent / "settings" / "settings.ini").read_text()
    ini.write_text(text.replace("[EOG]\n", "[EOG]\nmegnet_fallback = True\n")
                   + "\n[MEGNET]\nprobability_threshold = 0.9\n")
    get_all_config_params(str(ini))
    out = capsys.readouterr().out
    assert "ignored: [EOG] megnet_fallback, [MEGNET]." in out
    assert "MEGnet is a plugin now" in out


def test_the_runs_settings_copy_keeps_a_non_utf8_file_and_adds_the_plugin(installed, tmp_path):
    """A settings.ini saved as ANSI on Windows used to stop the run's save."""
    from meg_qc.calculation.settings_reading import settings_snapshot
    from meg_qc.outputs import Analysis, write
    installed(("fakeref", fake_plugin))
    src = tmp_path / "settings.ini"
    original = "[GENERAL]\n# J\xfcrgen\nSTD = True\n".encode("cp1252")
    src.write_bytes(original)
    dst = write(Analysis(root=tmp_path / "M", source=tmp_path / "M", dataset=tmp_path),
                "used_settings", settings_snapshot(src), stamp="Date20261125Time193347")
    out = dst.read_bytes()
    assert out.startswith(original) and b"[FAKEREF]" in out


# ── MEGnet, the plugin that is part of MEEGqc ─────────────────────────────

def test_megnet_needs_exactly_what_the_megnet_extra_installs():
    """``pip install meg_qc[megnet]`` and the Plugins window install the same."""
    from pathlib import Path
    from meg_qc.plugins.catalog import entry

    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    extra = re.search(r'^megnet = \[(.*?)\]', text, re.M | re.S).group(1)
    assert tuple(re.findall(r'"([^"]+)"', extra)) == entry("megnet").requirements


@pytest.mark.parametrize("present, expected", [({"megnet-neuro"}, True), (set(), False)])
def test_a_built_in_plugin_counts_as_installed_only_with_its_libraries(monkeypatch, present, expected):
    """Both ways, whatever this environment has: CI's coverage (MEGnet absent) and a developer's
    (MEGnet installed) then run the same lines (step T)."""
    from meg_qc.plugins import catalog

    def distribution(name):
        if name not in present:
            raise catalog.metadata.PackageNotFoundError(name)
        return SimpleNamespace(metadata={"Name": name})

    monkeypatch.setattr(catalog.metadata, "distribution", distribution)
    assert catalog.requirements_installed(catalog.entry("megnet")) is expected


@pytest.mark.parametrize("version, shown", [("0.3.6", "0.3.6"), (None, "?")])
def test_a_built_in_plugin_is_listed_with_its_librarys_version_or_a_question_mark(monkeypatch, version, shown):
    from meg_qc.plugins.catalog import entry

    def library_version(name):
        if version is None:
            raise registry.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(registry.metadata, "version", library_version)
    found = registry._load_built_in(entry("megnet"))
    assert (found.package, found.package_version, found.plugin is not None) == ("megnet-neuro", shown, True)


def test_megnet_loads_once_its_libraries_are_installed(installed):
    installed(built_in=True)
    (found,) = registry.discover()
    assert found.plugin is not None, found.error
    assert (found.name, found.package) == ("megnet", "megnet-neuro")
    import meg_qc
    assert found.plugin.version == meg_qc.__version__
    installed(built_in=False)
    assert registry.discover() == []


def test_megnet_is_installed_and_removed_through_its_libraries(installed, monkeypatch):
    monkeypatch.setattr(manage, "_installation", lambda: None)
    monkeypatch.setattr(manage, "_has_pip", lambda: True)
    assert manage.installer_command("install", manage.resolve_spec("megnet")) == [
        sys.executable, "-m", "pip", "install", "megnet-neuro>=0.3.6,<=0.3.6"]
    installed(built_in=True)
    assert manage.package_of("megnet") == ["megnet-neuro"]
    assert manage.package_of("megnet-neuro") == ["megnet-neuro"]
    installed(built_in=False)
    assert manage.package_of("megnet") == ["megnet-neuro"]


def test_the_old_separate_megnet_package_is_explained_not_loaded(installed, monkeypatch):
    """It was the plugin until MEEGqc included it; where it is still installed
    it would claim the same name."""
    class OldPackage(FakeEntryPoint):
        def load(self):
            raise AssertionError("must not be imported")

    monkeypatch.setattr(registry.metadata, "entry_points",
                        lambda group=None: [OldPackage("megnet", None, package="meegqc-megnet")])
    monkeypatch.setattr(registry, "requirements_installed", lambda item: True)
    found = registry.discover(refresh=True)
    assert [f.plugin is not None for f in found] == [True, False]
    assert found[0].package == "megnet-neuro"
    assert "MEEGqc now includes MEGnet" in found[1].error
    assert "meegqc-plugins remove meegqc-megnet" in found[1].error
    assert manage.package_of("meegqc-megnet") == ["meegqc-megnet"]
    registry._FOUND = None


def test_megnet_code_imports_no_heavy_library_before_it_runs():
    """Loading the plugin (what the registry does) imports neither MEGnet,
    Keras nor PyTorch: only analyzing a recording with it does."""
    import subprocess
    code = ("import sys; import meg_qc.plugins.megnet as m; m.plugin(); "
            "print(sorted(n for n in ('MEGnet', 'keras', 'torch', 'tensorflow') if n in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
