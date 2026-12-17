"""Cold-blooded colour palette for the manuscript and supporting figures.

`cold_blooded` reimplements the analytic map of M. Ulmestrand's perfect-cmaps
(MIT licence, https://github.com/m-ulmestrand/perfect-cmaps,
`color_utils.cold_blooded`), and `cold_blooded_l` rescales its CIELAB lightness
to rise linearly from black to white, as the package's `cold_blooded_l` (alias
`ectotherm_l`) does. The channel order `ijk` permutes red, green and blue
without changing the lightness profile:

- BLOOD_ICE (the package default): black, blood red, neutral grey, ice cyan, white;
- GREEN_PINK: black, green, grey, pink, white;
- NAVY_KHAKI: black, navy, grey, khaki, white.

The same implementation is used for the figures of our other manuscripts, so
that colours mean the same thing across papers.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

BLOOD_ICE = (0, 1, 2)
GREEN_PINK = (1, 0, 2)
NAVY_KHAKI = (2, 1, 0)

# sRGB (D65) <-> CIELAB
_M = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_WHITE = _M @ np.ones(3)


def _decode(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _encode(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    xyz = _decode(np.asarray(rgb, float)) @ _M.T / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > 6 / 29, f**3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE
    return _encode(xyz @ np.linalg.inv(_M).T)


def cold_blooded(x: np.ndarray, ijk: tuple[int, int, int] = BLOOD_ICE) -> np.ndarray:
    """RGB values of the analytic cold-blooded map at positions x in [0, 1]."""
    i, j, k = ijk
    x = np.asarray(x, float)
    out = np.zeros((*x.shape, 3))
    period = 2 * np.pi
    out[..., j] = x**2 - x / period * np.sin(period * x)
    out[..., k] = ((1 - np.cos(period / 2 * x)) / 2) ** 2
    out[..., i] = 3 * x**2 - out[..., j] - out[..., k]
    out = np.sqrt(np.clip(out, 0, None))
    return out / out.max()


def cold_blooded_l(x: np.ndarray, ijk: tuple[int, int, int] = BLOOD_ICE) -> np.ndarray:
    """Cold-blooded map with CIELAB lightness rising linearly from 0 to 100."""
    grid = np.linspace(0, 1, 1001)
    lab = srgb_to_lab(cold_blooded(grid, ijk))
    lab[:, 0] = np.linspace(0, 100, len(grid))
    rgb = np.clip(lab_to_srgb(lab), 0, 1)
    x = np.asarray(x, float)
    return np.stack([np.interp(x, grid, rgb[:, c]) for c in range(3)], axis=-1)


def cmap(
    ijk: tuple[int, int, int] = BLOOD_ICE,
    lo: float = 0.0,
    hi: float = 1.0,
    reverse: bool = False,
    name: str = "cold_blooded",
) -> LinearSegmentedColormap:
    """Linear-lightness cold-blooded map, optionally truncated to [lo, hi]."""
    x = np.linspace(lo, hi, 256)
    return LinearSegmentedColormap.from_list(name, cold_blooded_l(x[::-1] if reverse else x, ijk))


def color(position: float, ijk: tuple[int, int, int] = BLOOD_ICE) -> str:
    """Hex colour of the linear-lightness map at one position; its CIELAB lightness is 100 * position."""
    return to_hex(cold_blooded_l(np.array([position]), ijk)[0])


def tint(c: str, f: float) -> str:
    """Blend a colour towards white by the fraction f."""
    return to_hex(np.array(to_rgb(c)) * (1 - f) + f)
