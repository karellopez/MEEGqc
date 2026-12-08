"""Where a subject report's maps put a recording's channels (M3.3): the sensors' positions from its Digitization
table, the helmet or the head they are drawn on, and the maps of a card in their views (2-D, boxes, 3-D)."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from meg_qc.report import geometry as G
from meg_qc.report import head3d as H
from meg_qc.report.figures import maps as P
from meg_qc.report.markup import E
from meg_qc.report.page import Key
from meg_qc.report.reading import RecordingData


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
        helmet_ref = head_ref = None
        if sensors and rec.modality == "meg":
            helmet_ref, head_ref = self._helmet_refs(rec, dev_head)
        place = P.Place(sensors, types, areas, rec.system, rec.info, dev_head, helmet_ref, head_ref)
        if sensors and rec.modality != "meg":
            self._eeg_head(rec, sensors, place)
        self.places[rec.key] = place
        return place

    def _helmet_refs(self, rec: RecordingData, dev_head) -> Tuple[Optional[str], Optional[str]]:
        """The recording's helmet (in head coordinates when the device-to-head transform is known) and its scaled
        generic head; (None, None) when the helmet cannot be drawn."""
        helmet_ref = head_ref = None
        try:
            rr, tris, _name = G.helmet(rec.system)
            if dev_head is not None:
                rr = G.apply(dev_head, rr)
            helmet_ref = self.mesh_ref(rr, tris, f"helmet-{rec.key}")
            if dev_head is not None:
                head_ref = self.head_ref(rec)
        except Exception:  # noqa: BLE001 - a 3-D extra, never a reason to fail the report
            helmet_ref = None
        return helmet_ref, head_ref

    def _eeg_head(self, rec: RecordingData, sensors, place: P.Place) -> None:
        """MNE's average head on an EEG recording's electrodes (:func:`meg_qc.report.head3d.fit_head`), or what is
        drawn without it (``place.head_note``)."""
        eeg = np.array([s["pos"] for s in sensors if s["kind"] == "eeg"])
        fit = H.fit_head(eeg, H.fiducials(rec.digitization)) if len(eeg) else None
        if fit is not None:
            place.head_ref = self.mesh_ref(fit.vertices, fit.triangles, f"head-{rec.key}")
            place.head_fit = fit
        elif len(eeg) < H.MIN_ELECTRODES:
            place.head_note = (f"The electrodes alone: {len(eeg)} placed electrodes are too few to place the average "
                               "head on them.")
        else:
            place.head_note = ("The electrodes alone: the average head could not be placed with these electrodes on "
                               "its scalp.")

    def mesh_ref(self, rr, tris, name: str) -> str:
        from meg_qc.report.figures.common import arr

        return self.r.share({"x": arr(rr[:, 0], "f4"), "y": arr(rr[:, 1], "f4"), "z": arr(rr[:, 2], "f4"),
                             "i": arr(tris[:, 0], "i4"), "j": arr(tris[:, 1], "i4"), "k": arr(tris[:, 2], "i4")},
                            name=name)

    def head_ref(self, rec: RecordingData) -> str:
        """The generic head (fsaverage's) scaled to the recording's head (:func:`geometry.head_scale`)."""
        rr, tris = G.generic_head()
        return self.mesh_ref(rr * G.head_scale(rec.digitization), tris, f"head-{rec.key}")

    def map_key(self, rec: RecordingData, layers: List[P.Layer], flags: P.Flags, helps: Tuple[str, str, str],
                label: str = "") -> Optional[Key]:
        views = P.map_views(layers, self.place(rec), flags, help_2d=helps[0], help_boxes=helps[1], help_3d=helps[2])
        out = {}
        notes = {}
        for view, specs in views.items():
            ids = [self.add(s) for s in specs]
            if ids:
                out[view] = ids
                note = specs[0].get("note") if view != "3d" else specs[0].get("note_3d")
                if note:
                    notes[view] = E(note)
        if not out:
            return None
        return Key(views=out, label=label, notes=notes)


__all__ = ["MapPlaces"]
