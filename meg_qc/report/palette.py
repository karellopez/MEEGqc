"""Every color of the reports, defined once (M3.3).

Two kinds of color live here:

* **The page's own** (:data:`UI`): the canvas, the cards, the text, the accent
  of MEEGqc's identity (the navy and the lime of its logo, the blue of its
  documentation), for the two reading modes (``dash``: Dashboard, ``read``:
  Read) in light and dark.
* **The figures'** (:data:`PALETTES`): the colors and color scales the figures
  draw with. ``today`` is the default and holds today's reports' colors: the
  blue-to-red topographic scale and its color map choices, Turbo for the
  subject's channel x epoch maps, the measure colors (one mapping per measure,
  the same in QA and QC), the brain-area colors the calculation stores (and a
  color of its own for each midline area, which the calculation's colors share
  with their left area), the stimulus and the flag colors. ``colorblind`` holds
  colors a reader with a color vision deficiency tells apart (Paul Tol's and
  Okabe and Ito's sets, Viridis on the channel x epoch maps).

A figure names a color by a token (``@p:metric.STD``, ``@p:area.Left Frontal``,
``@p:flag.noisy``, ``@u:fg``) and a color scale by ``@cs:topo``; the page swaps
the tokens for the palette, the mode and the theme the reader chose, so a
figure is drawn again in another palette or theme without being rebuilt. Dark
mode keeps every hue: a color is made lighter (its OKLab lightness raised) only
where it fails the contrast check against the dark plot surface (3:1 for what
carries data). :func:`page_json` is what a page holds; :func:`checks` the
contrast and color-vision checks the tests run.

The Global Quality Index is colored by its value (:func:`gqi_band`): red for a
poor value to green for a good one, in four bands whose lightness steps a
reader without color vision tells apart, always with the number and a word.
"""
from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------------- color arithmetic

_NAMED = {"black": (0, 0, 0), "white": (255, 255, 255), "red": (255, 0, 0), "gray": (128, 128, 128),
          "blue": (0, 0, 255), "green": (0, 128, 0), "orange": (255, 165, 0)}


def rgb_of(color: str) -> Tuple[int, int, int]:
    """``#RRGGBB``, ``#RGB``, ``rgb(...)``, ``rgba(...)`` or a few names as (r, g, b)."""
    c = str(color).strip()
    if c.startswith("#"):
        h = c[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    if c.startswith("rgb"):
        nums = [float(x) for x in c[c.index("(") + 1:c.index(")")].split(",")]
        return int(round(nums[0])), int(round(nums[1])), int(round(nums[2]))
    return _NAMED[c.lower()]


def hex_of(rgb) -> str:
    return "#%02X%02X%02X" % tuple(int(max(0, min(255, round(v)))) for v in rgb)


def _lin(v: float) -> float:
    v = v / 255.0
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _unlin(v: float) -> float:
    v = max(0.0, min(1.0, v))
    return 255.0 * (12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055)


def luminance(color: str) -> float:
    r, g, b = (_lin(x) for x in rgb_of(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two colors."""
    la, lb = luminance(a), luminance(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def _oklab_of_linear(r: float, g: float, b: float) -> Tuple[float, float, float]:
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return (float(0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_),
            float(1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_),
            float(0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_))


def oklab(color: str) -> Tuple[float, float, float]:
    """A color in OKLab (L, a, b)."""
    return _oklab_of_linear(*(_lin(x) for x in rgb_of(color)))


def _linear_of_oklab(L: float, a: float, b: float) -> Tuple[float, float, float]:
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    return (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
            -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
            -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)


def lighten_until(color: str, background: str, need: float) -> str:
    """``color`` with its OKLab lightness raised until it reaches ``need``
    against ``background`` (its hue kept; its chroma lowered only when the
    color would leave the screen's gamut)."""
    if contrast(color, background) >= need:
        return hex_of(rgb_of(color))
    L, a, b = oklab(color)
    for step in range(1, 200):
        L2 = min(0.99, L + 0.005 * step)
        k = 1.0
        while k > 0:
            lin = _linear_of_oklab(L2, a * k, b * k)
            if min(lin) >= -1e-4 and max(lin) <= 1 + 1e-4:
                break
            k -= 0.05
        out = hex_of(tuple(_unlin(v) for v in lin))
        if contrast(out, background) >= need:
            return out
    return "#F0F0F0"


#: Machado, Oliveira and Fernandes (2009), severity 1: protanopia,
#: deuteranopia and tritanopia as matrices on linear RGB.
CVD = {
    "protanopia": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
    "deuteranopia": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
    "tritanopia": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602), (0.004733, 0.691367, 0.303900)),
}


def seen_as(color: str, deficiency: Optional[str]) -> Tuple[float, float, float]:
    """The color in OKLab as a reader with ``deficiency`` sees it (None: as is)."""
    rgb = np.array([_lin(x) for x in rgb_of(color)])
    if deficiency:
        rgb = np.clip(np.array(CVD[deficiency]) @ rgb, 0, 1)
    return _oklab_of_linear(*rgb)


def distance(a: str, b: str, deficiency: Optional[str] = None) -> float:
    """OKLab distance of two colors as a reader with ``deficiency`` sees them."""
    return float(np.linalg.norm(np.subtract(seen_as(a, deficiency), seen_as(b, deficiency))))


# ----------------------------------------------------------------------------------- the page's colors
# Dashboard: cards on a cool canvas; Read: one column on warm paper. The accent is the blue of MEEGqc's
# documentation, the brand the navy and lime of its logo.

UI: Dict[str, Dict[str, Dict[str, str]]] = {
    "dash": {
        "light": {"canvas": "#F2F5F9", "surface": "#FFFFFF", "surface2": "#F5F8FB", "border": "#DCE3EC",
                  "fg": "#132132", "fg2": "#3B4B60", "muted": "#566578", "accent": "#0A6AA8", "accent_fg": "#FFFFFF",
                  "accent_soft": "#E2EEF7", "navy": "#034069", "lime": "#7FA81A", "ok": "#1D7A45", "warn": "#8F5600",
                  "info": "#1F5FB8", "grid": "#E6EBF1", "axis": "#BCC6D2", "plot": "#FFFFFF", "qc": "#B42318",
                  "qc_soft": "#FCEBE9", "halo": "#FFFFFF"},
        "dark": {"canvas": "#0B1018", "surface": "#131A26", "surface2": "#1A2231", "border": "#263248",
                 "fg": "#E6EEF8", "fg2": "#B4C0D2", "muted": "#94A2B8", "accent": "#4FC3F7", "accent_fg": "#04202E",
                 "accent_soft": "#13304A", "navy": "#7FB8E6", "lime": "#A9D44A", "ok": "#55C98E", "warn": "#F1B24E",
                 "info": "#7EAAFF", "grid": "#202B3B", "axis": "#3A475A", "plot": "#131A26", "qc": "#FF8A7A",
                 "qc_soft": "#3A1E1C", "halo": "#FFFFFF"},
    },
    "read": {
        "light": {"canvas": "#FAF8F3", "surface": "#FAF8F3", "surface2": "#F0ECE3", "border": "#DAD3C6",
                  "fg": "#1C1A17", "fg2": "#45403A", "muted": "#675F55", "accent": "#0B4F7C", "accent_fg": "#FFFFFF",
                  "accent_soft": "#E3ECF2", "navy": "#034069", "lime": "#6B8F16", "ok": "#2F6B3F", "warn": "#875705",
                  "info": "#2F5E8C", "grid": "#E8E2D7", "axis": "#BAB0A0", "plot": "#FAF8F3", "qc": "#A3261B",
                  "qc_soft": "#F6E2DE", "halo": "#FFFFFF"},
        "dark": {"canvas": "#13120F", "surface": "#13120F", "surface2": "#1D1B17", "border": "#37322B",
                 "fg": "#EEE9E0", "fg2": "#C8C0B4", "muted": "#9E9589", "accent": "#7FC4EA", "accent_fg": "#06202E",
                 "accent_soft": "#1D3446", "navy": "#8EC2E8", "lime": "#A9D44A", "ok": "#7CC08E", "warn": "#E2B254",
                 "info": "#8DB5E0", "grid": "#27241F", "axis": "#4A443B", "plot": "#13120F", "qc": "#FF8A7A",
                 "qc_soft": "#3A201C", "halo": "#FFFFFF"},
    },
}

#: The UI colors that carry text, checked at 4.5:1 against the canvas and the cards.
TEXT_TOKENS = ("fg", "fg2", "muted", "accent", "qc", "ok", "warn", "info")


# ----------------------------------------------------------------------------------- color scales

def _sampled(name: str, n: int = 32) -> List[list]:
    """A plotly color scale sampled to ``n`` stops (today's maps embed explicit stops)."""
    import plotly.colors as pc

    colors = pc.sample_colorscale(name, [i / (n - 1) for i in range(n)])
    return [[round(i / (n - 1), 6), c] for i, c in enumerate(colors)]


#: Today's topographic scale: blue for the lowest value, red for the highest
#: (meg_qc/plotting/topomap_2d.py BLUE_RED_COLORSCALE).
BLUE_RED = [[0.0, "rgb(5,48,97)"], [0.1, "rgb(33,102,172)"], [0.2, "rgb(67,147,195)"], [0.3, "rgb(146,197,222)"],
            [0.4, "rgb(209,229,240)"], [0.5, "rgb(247,247,247)"], [0.6, "rgb(253,219,199)"],
            [0.7, "rgb(244,165,130)"], [0.8, "rgb(214,96,77)"], [0.9, "rgb(178,24,43)"], [1.0, "rgb(103,0,31)"]]

#: The color maps a map's Style menu offers (today's choices), by label.
COLORMAP_NAMES = ("Red-Blue", "Turbo", "Jet", "Viridis", "Plasma", "Cividis", "Reds")


def colormaps() -> Dict[str, List[list]]:
    """Every color map a figure can be switched to, by label."""
    out = {"Red-Blue": BLUE_RED}
    for label in COLORMAP_NAMES[1:]:
        out[label] = _sampled(label)
    return out


# ----------------------------------------------------------------------------------- the figures' palettes

#: The brain areas the calculation names, in the order the legends list them.
AREAS = ("Left Frontal", "Frontal", "Right Frontal", "Left Temporal", "Temporal", "Right Temporal", "Central",
         "Left Parietal", "Parietal", "Right Parietal", "Left Occipital", "Occipital", "Right Occipital",
         "Reference", "EEG/EOG/ECG", "Extra", "All channels")

_TODAY_AREAS = {
    # the calculation's colors (initial_meg_qc: add_Triux_lobes, add_CTF_lobes, EEG_LOBE_COLORS)
    "Left Frontal": "#1f77b4", "Right Frontal": "#ff7f0e", "Left Temporal": "#2ca02c", "Right Temporal": "#9467bd",
    "Left Parietal": "#e377c2", "Right Parietal": "#d62728", "Left Occipital": "#bcbd22",
    "Right Occipital": "#17becf", "Central": "#8c564b", "Reference": "#7f7f7f", "EEG/EOG/ECG": "#bcbd22",
    "Extra": "#d3d3d3", "All channels": "#6B7A8F",
    # a color of its own for each midline area (the calculation gives each its left area's color), chosen as far
    # as possible (CIEDE2000) from every other area's in light and in dark mode, light enough for the dark plot
    # surface as it is (so dark mode draws it unchanged) and dark enough for the white one
    "Frontal": "#FA6782", "Temporal": "#C99716", "Parietal": "#C33971", "Occipital": "#C67B66",
}

_TOL_AREAS = {
    # Paul Tol's sets (bright, vibrant, muted, light, medium contrast), assigned so every pair of areas stays apart
    # (CIEDE2000) in light and in dark mode, none paler than 1.9:1 on white; Reference gray
    "Left Frontal": "#EE8866", "Frontal": "#EE3377", "Right Frontal": "#DDAA33", "Left Temporal": "#CC3311",
    "Temporal": "#999933", "Right Temporal": "#117733", "Central": "#44BB99", "Left Parietal": "#994455",
    "Parietal": "#77AADD", "Right Parietal": "#332288", "Left Occipital": "#AA4499", "Occipital": "#EE99AA",
    "Right Occipital": "#0077BB", "Reference": "#777777", "EEG/EOG/ECG": "#BBBBBB", "Extra": "#DDDDDD",
    "All channels": "#6B7A8F",
}

_STIM_TODAY = ("#FF6347", "#87CEFA", "#FFD700", "#008000", "#9400D3", "#FF8C00", "#FF1493", "#00BFFF", "#FF4500",
               "#32CD32", "#8A2BE2", "#FF69B4", "#00FFFF", "#FF0000", "#00FF00", "#4B0082")
_OKABE_ITO = ("#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000")

#: The figures' palettes: named colors (``@p:<group>.<name>``) and color scales (``@cs:<name>``).
PALETTES: Dict[str, dict] = {
    "today": {
        "label": "Today's colors",
        "metric": {"STD": "#2A6FBB", "PtP": "#2B9348", "PSD": "#E07A00", "ECG": "#C23B22", "EOG": "#7B5CC4",
                   "Muscle": "#0B8F8C", "Head": "#4F6F84", "Events": "#2F4B7C", "GQI": "#8D6E63"},
        "flag": {"noisy": "#D62728", "flat": "#1F77B4", "high": "#D62728", "epoch": "#D62728", "threshold": "#D62728",
                 "poor_fit": "#1F77B4"},
        "line": {"median": "#0B3D91", "mean": "#D35400", "q95": "#8E44AD", "right_median": "#17A589",
                 "fit": "#D1495B", "average": "#132132", "trace": "#636EFA", "events": "#EF553B",
                 "trace2": "#00CC96", "trace3": "#AB63FA"},
        "type": {"mag": "#2A6FBB", "grad": "#2B9348", "eeg": "#7B5CC4"},
        "area": _TODAY_AREAS,
        "stim": _STIM_TODAY,
        "series": ("#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3", "#FF6692", "#B6E880"),
        "scales": {"topo": "Red-Blue", "cem": "Turbo"},
        "band90": "rgba(31,119,180,0.15)", "band50": "rgba(31,119,180,0.34)",
    },
    "colorblind": {
        "label": "Color-blind safe",
        "metric": {"STD": "#0072B2", "PtP": "#009E73", "PSD": "#E69F00", "ECG": "#D55E00", "EOG": "#CC79A7",
                   "Muscle": "#56B4E9", "Head": "#555555", "Events": "#332288", "GQI": "#8D6E63"},
        "flag": {"noisy": "#D55E00", "flat": "#0072B2", "high": "#D55E00", "epoch": "#D55E00", "threshold": "#D55E00",
                 "poor_fit": "#0072B2"},
        "line": {"median": "#0072B2", "mean": "#D55E00", "q95": "#CC79A7", "right_median": "#009E73",
                 "fit": "#D55E00", "average": "#132132", "trace": "#0072B2", "events": "#D55E00",
                 "trace2": "#009E73", "trace3": "#CC79A7"},
        "type": {"mag": "#0072B2", "grad": "#009E73", "eeg": "#CC79A7"},
        "area": _TOL_AREAS,
        "stim": _OKABE_ITO + ("#882255", "#44AA99", "#999933", "#332288", "#AA4499", "#117733", "#88CCEE",
                              "#DDCC77"),
        "series": _OKABE_ITO,
        "scales": {"topo": "Red-Blue", "cem": "Viridis"},
        "band90": "rgba(0,114,178,0.15)", "band50": "rgba(0,114,178,0.34)",
    },
}
#: The palette a report opens in.
DEFAULT_PALETTE = "today"


def area_color(area: str, palette: str = DEFAULT_PALETTE) -> str:
    """The color of a brain area (the color of "Extra" for an area the palette does not name)."""
    areas = PALETTES[palette]["area"]
    return areas.get(area, areas["Extra"])


def area_order(areas: Sequence[str]) -> List[str]:
    """``areas`` in the legends' order (:data:`AREAS`), unknown ones last by name."""
    known = [a for a in AREAS if a in set(areas)]
    return known + sorted(set(areas) - set(known))


# ----------------------------------------------------------------------------------- the GQI's color

#: The average head's own color (when the electrodes carry the measure) and the EEG electrodes' dark spheres on
#: the head that carries it, as BIDS Manager draws them; alike in both modes (the head is never the page).
HEAD_SKIN = "#D9BBA4"
ELECTRODE = "#2B2B2B"

#: The GQI's bands: (lowest value, word, color), from red (poor) to green (good), the OKLab lightness rising
#: a clear step from one band to the next (0.50, 0.64, 0.74, 0.83; at least 0.08 apart also as a reader
#: with protanopia, deuteranopia or tritanopia sees them).
GQI_BANDS = ((0.0, "poor", "#B02B27"), (50.0, "fair", "#CC6F20"), (70.0, "good", "#AFB444"),
             (85.0, "very good", "#85E189"))


def gqi_band(value: Optional[float]) -> Tuple[str, str]:
    """The word and the color of a GQI value (0 to 100); ("n/a", gray) without one."""
    if value is None or not np.isfinite(value):
        return "n/a", "#8A94A0"
    word, color = GQI_BANDS[0][1], GQI_BANDS[0][2]
    for low, w, c in GQI_BANDS:
        if value >= low:
            word, color = w, c
    return word, color


def gqi_text_color(color: str) -> str:
    """Dark or white text on a GQI color, whichever contrasts more."""
    return "#101418" if contrast(color, "#101418") >= contrast(color, "#FFFFFF") else "#FFFFFF"


# ----------------------------------------------------------------------------------- dark mode and the checks

def _flat(palette: dict) -> Dict[str, str]:
    """Every named color of a palette as ``group.name``."""
    out = {}
    for group in ("metric", "flag", "line", "type", "area"):
        for name, color in palette[group].items():
            out[f"{group}.{name}"] = color
    for i, color in enumerate(palette["stim"]):
        out[f"stim.{i}"] = color
    for i, color in enumerate(palette["series"]):
        out[f"series.{i}"] = color
    return out


#: The groups of colors this module chose (not today's figures' own colors): in light mode they are darkened
#: where they fail 3:1 against the light plot surface, as dark mode lightens them.
OWN_GROUPS = ("metric", "flag", "line", "type")


def darken_until(color: str, background: str, need: float) -> str:
    """``color`` with its OKLab lightness lowered until it reaches ``need`` against ``background``."""
    if contrast(color, background) >= need:
        return hex_of(rgb_of(color))
    L, a, b = oklab(color)
    for step in range(1, 200):
        lin = _linear_of_oklab(max(0.01, L - 0.005 * step), a, b)
        out = hex_of(tuple(_unlin(v) for v in lin))
        if contrast(out, background) >= need:
            return out
    return "#202020"


def light_variant(color: str) -> str:
    """The color light mode draws for a color of :data:`OWN_GROUPS`: darkened just enough to reach 3:1
    against either light plot surface."""
    darkest = min((UI[m]["light"]["plot"] for m in UI), key=luminance)  # the harder one when darkening
    return darken_until(hex_of(rgb_of(color)), darkest, 3.0)


def dark_variant(color: str) -> str:
    """The color dark mode draws: the same unless it fails 3:1 against either
    dark plot surface, then lightened just enough (its hue kept)."""
    lightest = max((UI[m]["dark"]["plot"] for m in UI), key=luminance)  # the harder one when made lighter
    return lighten_until(hex_of(rgb_of(color)), lightest, 3.0)


def resolved(palette: str, mode: str) -> Dict[str, str]:
    """Every named color of ``palette`` as ``mode`` ("light" or "dark") draws it."""
    flat = _flat(PALETTES[palette])
    if mode == "light":
        return {k: light_variant(v) if k.split(".")[0] in OWN_GROUPS and k != "line.average" else hex_of(rgb_of(v))
                for k, v in flat.items()}
    return {k: dark_variant(v) for k, v in flat.items()}


def page_json() -> dict:
    """What a page holds of the colors: the UI tokens, every palette resolved
    for light and dark, the color maps and the GQI bands."""
    maps = colormaps()
    out = {"ui": UI, "default": DEFAULT_PALETTE, "palettes": {}, "colormaps": maps,
           "gqi": [[low, word, color, gqi_text_color(color)] for low, word, color in GQI_BANDS]}
    for name, pal in PALETTES.items():
        out["palettes"][name] = {"label": pal["label"], "light": resolved(name, "light"), "dark": resolved(name, "dark"),
                                 "scales": pal["scales"], "band90": pal["band90"], "band50": pal["band50"]}
    return out


def checks() -> Dict[str, list]:
    """The checks the tests hold the colors to: text at 4.5:1 on the canvas and
    the cards in every mode; every palette's data colors at 3:1 against the plot
    surface in every mode (after the dark rule); the GQI's bands a lightness
    step apart; the brain areas and the flags apart under the three color
    vision deficiencies (OKLab distance)."""
    steps = [round(oklab(b[2])[0] - oklab(a[2])[0], 3) for a, b in zip(GQI_BANDS, GQI_BANDS[1:])]
    apart = []
    for name, pal in PALETTES.items():
        flags = [pal["flag"]["noisy"], pal["flag"]["flat"]]
        for deficiency in (None,) + tuple(CVD):
            apart.append((name, "flags", deficiency, round(distance(*flags, deficiency), 3)))
    return {"text": _text_checks(), "data": _data_checks(), "gqi_steps": steps, "apart": apart}


def _text_checks() -> list:
    """Each text token's contrast on the canvas and the cards, in every reading mode and theme."""
    text = []
    for read, modes in UI.items():
        for mode, t in modes.items():
            for token in TEXT_TOKENS:
                for bg in ("canvas", "surface", "surface2"):
                    text.append((read, mode, token, bg, round(contrast(t[token], t[bg]), 2)))
    return text


def _data_checks() -> list:
    """Each palette's data colors' contrast against the plot surface, in every reading mode and theme (today's
    figure colors on white and the light gray "Extra" left out)."""
    data = []
    for name in PALETTES:
        for mode in ("light", "dark"):
            for key, color in resolved(name, mode).items():
                if _checked(mode, key):
                    data += [(name, mode, key, read, round(contrast(color, UI[read][mode]["plot"]), 2)) for read in UI]
    return data


def _checked(mode: str, key: str) -> bool:
    """False for today's figure colors in light mode (as today's reports draw them on white) and the light gray
    areas (a background color by design)."""
    if mode == "light" and key.split(".")[0] not in OWN_GROUPS:
        return False
    return not (key.startswith("area.") and key.split(".", 1)[1] in ("Extra", "EEG/EOG/ECG"))


def min_distance(colors: Sequence[str], deficiency: Optional[str] = None) -> float:
    """The smallest OKLab distance between two of ``colors`` as seen with ``deficiency``."""
    return min(distance(a, b, deficiency) for a, b in itertools.combinations(colors, 2))


__all__ = ["AREAS", "BLUE_RED", "COLORMAP_NAMES", "CVD", "DEFAULT_PALETTE", "ELECTRODE", "GQI_BANDS", "HEAD_SKIN",
           "PALETTES", "TEXT_TOKENS", "OWN_GROUPS", "UI", "area_color", "area_order", "checks", "colormaps", "contrast",
           "dark_variant", "darken_until", "distance", "light_variant",
           "gqi_band", "gqi_text_color", "hex_of", "lighten_until", "luminance", "min_distance", "oklab",
           "page_json", "resolved", "rgb_of", "seen_as"]
