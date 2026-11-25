"""The golden comparison: this tree's outputs equal a reference's, variant by
variant (roadmap M2.2, section 6).

Runs ``scripts/golden_runs.py`` on this source tree for one variant and
compares its outputs with the reference under ``--strict-order``
(``scripts/compare_outputs.py``): exit 0, nothing else accepted. Needs the
fixture bundle (``MEEGQC_TEST_DATA``) and the reference outputs
(``MEEGQC_GOLDEN``, the folder holding ``G1`` to ``G5``, about 1.3 GB, never
in the repository); skipped without either. One variant takes 2 to 8 minutes
(G2's reports are the longest); ``-k G4`` runs one.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.realdata

REPO = Path(__file__).resolve().parents[2]
GOLDEN = os.environ.get("MEEGQC_GOLDEN")


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not GOLDEN, reason="set MEEGQC_GOLDEN to the reference outputs (G1 to G5)")
@pytest.mark.parametrize("variant", ["G1", "G2", "G3", "G4", "G5"])
def test_this_tree_writes_the_reference_outputs(bundle, tmp_path, variant):
    reference = Path(GOLDEN) / variant
    if not reference.is_dir():
        pytest.skip(f"{reference} does not exist")
    runs, compare = _script("golden_runs"), _script("compare_outputs")
    work = tmp_path / "work"
    assert runs.main(["--tree", str(REPO), "--tag", "test", "--work", str(work), "--data", str(bundle),
                      "--only", variant]) == 0, f"a run failed: see {work / 'logs' / 'test'}"
    assert compare.main([str(reference), str(work / "out_test" / variant), "--strict-order"]) == 0
