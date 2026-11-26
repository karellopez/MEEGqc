"""The raw dataset, read through ancpbids: the one place it is loaded.

MEEGqc finds a dataset's subjects and recordings through ancpbids (the BIDS
suffix decides MEG or EEG, whatever the file format); its own outputs it
names, finds and writes through :mod:`meg_qc.outputs`, never through
ancpbids (roadmap M2.2, decision D1). So the raw dataset is loaded with its
``derivatives`` folder left out (decision D13): nothing MEEGqc reads is
there, and indexing it is what made the dataset slow to load and heavy to
hold (0.97 s and an 8.3 MB object with 720 recordings' outputs inside,
against 0.001 s and 0.01 MB without them; plan section 3). The subjects and
recordings listed are the same either way (the ``raw`` scope of an ancpbids
query never looks into ``derivatives``).

Every load also applies, once, MEEGqc's fix to ancpbids for datasets that
ship an empty (0-byte) or ``null`` JSON sidecar: ``json.load`` gives None
for both, and ancpbids' loader then fails on ``None.keys()``. It shows on
Windows, whose case-insensitive file system matches files that Linux and
macOS skip. The fix replaces two methods of ancpbids' loader and edits no
ancpbids file.

This is the only module that imports ancpbids (since roadmap 2.2 step 5 the
subject reports find their inputs through meg_qc.outputs too). Qt-free;
ancpbids is imported when a dataset is loaded, so importing this module
costs nothing (the GUI imports it).
"""
from __future__ import annotations

import os

from meg_qc.outputs.location import DERIVATIVES_FOLDER

_patched = False


def _patch_empty_sidecars() -> None:
    """Make ancpbids' loader accept an empty or ``null`` JSON sidecar (once)."""
    global _patched
    if _patched:
        return
    _patched = True
    try:
        from ancpbids.plugins.plugin_dsloader import DatasetPopulationPlugin as _DSP

        original_map_object = _DSP._map_object

        def contents_loader(self, json_file, original_file, model_type):
            json_object = original_file.load_contents()
            if json_object is None:
                return json_object
            self._map_object(model_type, json_object, json_file)
            return json_object

        def map_object(self, model_type, json_object, target=None):
            if target is None:
                target = model_type()
            if json_object is None:
                return target
            return original_map_object(self, model_type, json_object, target)

        _DSP._contents_loader = contents_loader
        _DSP._map_object = map_object
    except Exception:
        pass  # never stop a run over a defensive fix


def load_raw_dataset(path):
    """The raw BIDS dataset at ``path`` as an ancpbids dataset, contents read
    when used (``lazy_loading``), its ``derivatives`` folder not indexed.

    Always read from the folder itself: ancpbids 0.4 would otherwise load a
    ``.ancpbids-dataset.pickle`` found there instead, which lists the files
    of whenever it was made and runs whatever code it holds. (ancpbids 0.3
    never reads one, and has no such option: the attribute is then unused.)"""
    import ancpbids
    from ancpbids import DatasetOptions

    _patch_empty_sidecars()
    options = DatasetOptions(lazy_loading=True, ignore=[DERIVATIVES_FOLDER])
    options.ignore_pickle_file = True
    return ancpbids.load_dataset(os.fspath(path), options)
