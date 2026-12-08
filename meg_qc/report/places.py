"""Where a subject report's maps put a recording's channels (M3.3): the sensors' positions from its Digitization
table, the helmet or the head they are drawn on, and the maps of a card in their views (2-D, boxes, 3-D)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from meg_qc.report import geometry as G
from meg_qc.report import head_place as HP
from meg_qc.report.figures import maps as P
from meg_qc.report.markup import E
from meg_qc.report.page import Key
from meg_qc.report.reading import RecordingData
from meg_qc.report.surfaces import subdivided


class MapPlaces:
    """The places of :class:`meg_qc.report.subject.Builder`'s maps (its ``places``, ``r`` and ``add``), one per
    recording, and the maps of a card."""

    def place(self, rec: RecordingData) -> P.Place:
        """Where the recording's channels are (positions from its Digitization table) and its 3-D resources."""
        if rec.key in self.places:
            return self.places[rec.key]
        ch = rec.channels
        types = dict(zip(ch["name"], ch["type"]))
        areas = rec.area_of()
        sensors = G.sensors_of(rec.digitization, types)
        dev_head = G.device_to_head(rec.digitization)
        place = P.Place(sensors, types, areas, rec.system, rec.info, dev_head)
        if sensors and rec.modality == "meg":
            self._helmet_refs(rec, dev_head, place)
        if sensors and rec.modality != "meg":
            self._eeg_head(rec, sensors, place)
        self.places[rec.key] = place
        return place

    def _helmet_refs(self, rec: RecordingData, dev_head, place: P.Place) -> None:
        """The recording's helmet (in head coordinates when the device-to-head transform is known, divided finer so a
        field over it is smooth: :func:`meg_qc.report.surfaces.subdivided`) and its scaled generic head; neither when
        the helmet cannot be drawn."""
        try:
            rr, tris, _name = G.helmet(rec.system)
            rr, tris = subdivided(rr, tris)
            if dev_head is not None:
                rr = G.apply(dev_head, rr)
            place.helmet_ref = self.mesh_ref(rr, tris, f"helmet-{rec.key}")
            place.helmet_mesh = (rr, tris)
            if dev_head is not None:
                place.head_ref = self.head_ref(rec)
        except Exception:  # noqa: BLE001 - a 3-D extra, never a reason to fail the report
            place.helmet_ref = place.helmet_mesh = None

    def _eeg_head(self, rec: RecordingData, sensors, place: P.Place) -> None:
        """MNE's average head under an EEG recording's electrodes, placed by anatomy
        (:func:`meg_qc.report.head_place.place_head`), and the 3-D view's sentence saying how, or why the electrodes
        are drawn alone (``place.head_note``)."""
        eeg = [s for s in sensors if s["kind"] == "eeg"]
        placed, why = HP.place_head([s["name"] for s in eeg], np.array([s["pos"] for s in eeg]).reshape(-1, 3),
                                    HP.fiducials(rec.digitization))
        if placed is None:
            place.head_note = HP.WHY_ALONE[why].format(n=len(eeg))
            return
        place.head_ref = self.mesh_ref(placed.vertices, placed.triangles, f"head-{rec.key}")
        place.placed_head = placed
        place.head_note = HP.placed_words(placed)

    def mesh_ref(self, rr, tris, name: str) -> str:
        from meg_qc.report.figures.common import arr

        return self.r.share({"x": arr(rr[:, 0], "f4"), "y": arr(rr[:, 1], "f4"), "z": arr(rr[:, 2], "f4"),
                             "i": arr(tris[:, 0], "i4"), "j": arr(tris[:, 1], "i4"), "k": arr(tris[:, 2], "i4")},
                            name=name)

    def head_ref(self, rec: RecordingData) -> str:
        """The generic head (fsaverage's) placed by the recording's fiducials, its height fitted to the digitized
        head points (:func:`meg_qc.report.head_place.meg_head`)."""
        rr, tris = G.generic_head()
        matrix, shift = HP.meg_head(rec.digitization)
        return self.mesh_ref(rr @ matrix.T + shift, tris, f"head-{rec.key}")

    def map_key(self, rec: RecordingData, layers: List[P.Layer], flags: P.Flags, helps: Tuple[str, str, str],
                label: str = "", alt: Optional[Dict[str, List[P.Layer]]] = None, said: str = "") -> Optional[Key]:
        """The maps of a card's key in their views (3-D, 2-D, boxes); with ``alt`` (the same channels' other values,
        each one choice away on the card: :attr:`meg_qc.report.page.Card.values`, by the views' suffix) their maps
        too, as the views ``<view><suffix>``; ``said``, a sentence under every one of them."""
        out, notes = {}, {}
        for suffix, lays in [("", layers)] + list((alt or {}).items()):
            if not lays:
                continue
            views = P.map_views(lays, self.place(rec), flags, help_2d=helps[0], help_boxes=helps[1], help_3d=helps[2])
            for view, specs in views.items():
                ids = [self.add(s) for s in specs]
                if ids:
                    out[view + suffix] = ids
                    note = _note(specs[0], view, said)
                    if note:
                        notes[view + suffix] = E(note)
        if not out:
            return None
        return Key(views=out, label=label, notes=notes)


def _note(s: dict, view: str, said: str) -> str:
    """The sentence under a map's view: the figure's own (``note``, or ``note_3d`` in 3-D) and ``said``."""
    return " ".join(x for x in (s.get("note_3d") if view == "3d" else s.get("note"), said) if x)


__all__ = ["MapPlaces"]
