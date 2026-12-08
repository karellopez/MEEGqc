"""How far apart two colors look (M3.3c2): CIE L*a*b* and the CIEDE2000 color difference (Sharma, Wu and Dalal
2005), and every pair of brain areas' colors as each palette of :mod:`meg_qc.report.palette` draws them in each
theme, which the tests hold at :data:`AREAS_APART` or more (no reader takes one area for another).
"""
from __future__ import annotations

import itertools
from typing import List, Sequence, Tuple

import numpy as np

from meg_qc.report.palette import AREAS, PALETTES, _lin, resolved, rgb_of


def cie_lab(color: str) -> Tuple[float, float, float]:
    """A color in CIE L*a*b* (D65)."""
    r, g, b = (_lin(x) for x in rgb_of(color))
    xyz = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b, 0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
           0.0193339 * r + 0.1191920 * g + 0.9503041 * b)

    def f(t: float) -> float:
        return float(np.cbrt(t)) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29
    fx, fy, fz = (f(v / n) for v, n in zip(xyz, (0.95047, 1.0, 1.08883)))
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def _hue(b: float, a: float) -> float:
    return float(np.degrees(np.arctan2(b, a)) % 360)


def _hue_terms(h1: float, h2: float, c_product: float) -> Tuple[float, float]:
    """CIEDE2000's hue difference and mean hue (degrees)."""
    if c_product == 0:
        return 0.0, h1 + h2
    d = h2 - h1
    d = d - 360 if d > 180 else d + 360 if d < -180 else d
    mean = (h1 + h2) / 2 if abs(h1 - h2) <= 180 else (h1 + h2 + 360) / 2 if h1 + h2 < 360 else (h1 + h2 - 360) / 2
    return d, mean


def ciede2000(c1: str, c2: str) -> float:
    """The CIEDE2000 color difference of two colors (Sharma, Wu and Dalal 2005): about 2 a just noticeable
    difference, 10 or more two colors no reader takes for one."""
    return ciede2000_lab(cie_lab(c1), cie_lab(c2))


def ciede2000_lab(lab1: Sequence[float], lab2: Sequence[float]) -> float:
    """The CIEDE2000 difference of two CIE L*a*b* colors (the formula of :func:`ciede2000`)."""
    (L1, a1, b1), (L2, a2, b2) = lab1, lab2
    cb = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(cb ** 7 / (cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = float(np.hypot(a1p, b1)), float(np.hypot(a2p, b2))
    dh, hb = _hue_terms(_hue(b1, a1p), _hue(b2, a2p), c1p * c2p)
    dH = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))
    lb, cbp = (L1 + L2) / 2, (c1p + c2p) / 2
    t = (1 - 0.17 * np.cos(np.radians(hb - 30)) + 0.24 * np.cos(np.radians(2 * hb))
         + 0.32 * np.cos(np.radians(3 * hb + 6)) - 0.20 * np.cos(np.radians(4 * hb - 63)))
    rt = -np.sin(np.radians(60 * np.exp(-(((hb - 275) / 25) ** 2)))) * 2 * np.sqrt(cbp ** 7 / (cbp ** 7 + 25.0 ** 7))
    sl = 1 + 0.015 * (lb - 50) ** 2 / np.sqrt(20 + (lb - 50) ** 2)
    sc, sh = 1 + 0.045 * cbp, 1 + 0.015 * cbp * t
    dl, dc, dhh = (L2 - L1) / sl, (c2p - c1p) / sc, dH / sh
    return float(np.sqrt(dl ** 2 + dc ** 2 + dhh ** 2 + rt * dc * dhh))


#: The brain areas a figure can show together (the midline and lateral areas and the reference channels); the
#: other groups ("EEG/EOG/ECG", "Extra", "All channels") are never in a figure with them.
BRAIN_AREAS = AREAS[:14]
#: The smallest CIEDE2000 difference two brain areas' colors keep, in every palette and theme.
AREAS_APART = 12.0


def areas_apart() -> List[Tuple[str, str, str, str, float]]:
    """Every pair of brain areas' colors as each palette draws them in each theme, with their CIEDE2000
    difference (the test holds each at :data:`AREAS_APART` or more)."""
    out = []
    for name in PALETTES:
        for mode in ("light", "dark"):
            colors = resolved(name, mode)
            for a, b in itertools.combinations(BRAIN_AREAS, 2):
                out.append((name, mode, a, b, round(ciede2000(colors[f"area.{a}"], colors[f"area.{b}"]), 2)))
    return out


__all__ = ["AREAS_APART", "BRAIN_AREAS", "areas_apart", "cie_lab", "ciede2000", "ciede2000_lab"]
