"""MEGnet for MEEGqc: ECG and EOG references from ICA components.

MEGnet (Treacher et al., NeuroImage 2021; package ``megnet-neuro``) labels the
ICA components of a MEG recording as heartbeat, blink, eye movement or other.
This plugin gives MEEGqc's ECG and EOG metrics those components as reference
signals: computed only for the recordings whose own ECG or EOG is missing or
fails its checks, and standing in for it (``fallback``, the default), or
computed for every recording, analyzed beside the recorded references and
standing in when they fail (``always``).

It is part of MEEGqc, and the only plugin that is: its code ships with every
MEEGqc and is loaded only once its dependencies are installed (``megnet-neuro``,
which brings PyTorch and Keras), from MEEGqc's Plugins window, with
``meegqc-plugins install megnet`` or with ``pip install meg_qc[megnet]``.
Nothing imports MEGnet, Keras or PyTorch before a recording is analyzed with it
(``run.py`` does, inside ``compute``). The catalog entry
(``meg_qc.plugins.catalog``) says where the plugin is and what it needs.
"""
from __future__ import annotations

from importlib import resources
from typing import Mapping, Optional

from meg_qc import __version__
from meg_qc.plugins.api import PLUGIN_API_VERSION, Plugin, ReferenceResult
from meg_qc.plugins.megnet.applies import SYSTEMS, why_not


def _bool(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def parse_settings(section: Mapping[str, str]) -> dict:
    """The [MEGNET] section as MEGnet's parameters. MEGnet's classes (blink,
    cardiac, saccade) are fixed by its trained model, not settings."""
    params = {
        "probability_threshold": float(section.get("probability_threshold", 0.9)),
        "combine_components": _bool(section.get("combine_components", False)),
        "max_components_per_class": int(float(section.get("max_components_per_class", 2))),
    }
    thr = params["probability_threshold"]
    if not 0.0 <= thr <= 1.0:
        raise ValueError(f"probability_threshold = {thr} is outside 0-1 "
                         "(MEGnet's probabilities are 0-1)")
    if params["max_components_per_class"] < 1:
        raise ValueError("max_components_per_class must be at least 1")
    return params


class MegnetProvider:
    """MEGnet as a source of ECG/EOG reference signals."""

    def applies_to(self, raw, params: dict) -> Optional[str]:
        return why_not(raw)

    def compute(self, raw, params: dict, *, data_path: str, work_dir: str) -> ReferenceResult:
        from meg_qc.plugins.megnet.run import compute
        return compute(raw, params, data_path=data_path, work_dir=work_dir)


def plugin() -> Plugin:
    """What the registry loads once ``megnet-neuro`` is installed."""
    return Plugin(
        name="megnet",
        label="MEGnet",
        version=__version__,
        summary=("Heartbeat and eye-movement components found by MEGnet, used as "
                 f"ECG/EOG references. MEG recordings from {SYSTEMS} systems, at "
                 "least 105 s long."),
        api_version=PLUGIN_API_VERSION,
        settings_section="MEGNET",
        default_settings=resources.files("meg_qc.plugins.megnet").joinpath("settings.ini")
        .read_text(encoding="utf-8"),
        parse_settings=parse_settings,
        reference_provider=MegnetProvider(),
        homepage="https://github.com/ANCPLabOldenburg/MEEGqc/tree/main/meg_qc/plugins/megnet",
    )
