"""Mask geometry: Manhattan rectangles and their area-weighted rasterisation.

Conventions
-----------
* Lengths in metres; arrays indexed ``[y, x]`` (row = y, column = x), as in
  the Optical Diffraction Simulator's :class:`optics.Grid`.
* Pixel ``j`` is centred at ``x_j = (j - nx//2) dx`` and covers
  ``[x_j - dx/2, x_j + dx/2]``.
* Every rectangle describes a region that should be **cleared** in the resist
  (a mask opening). A "clear-field" line/space pattern is therefore written as
  its spaces.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from optics import Grid


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle ``[x0, x1] x [y0, y1]`` [m]."""

    x0: float
    x1: float
    y0: float
    y1: float

    def __post_init__(self) -> None:
        if not (self.x1 > self.x0 and self.y1 > self.y0):
            raise ValueError(f"degenerate rectangle {self}")

    @classmethod
    def centered(cls, cx: float, cy: float, w: float, h: float) -> Rect:
        return cls(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height

    def shifted(self, dx: float, dy: float) -> Rect:
        return Rect(self.x0 + dx, self.x1 + dx, self.y0 + dy, self.y1 + dy)

    def snapped(self, step: float) -> Rect:
        s = lambda v: round(v / step) * step
        return Rect(s(self.x0), s(self.x1), s(self.y0), s(self.y1))


def interval_coverage(centres: np.ndarray, d: float, lo: float, hi: float) -> np.ndarray:
    """Fraction of each cell ``[c - d/2, c + d/2]`` that lies inside ``[lo, hi]``."""
    a = np.maximum(centres - d / 2, lo)
    b = np.minimum(centres + d / 2, hi)
    cov = np.clip((b - a) / d, 0.0, 1.0)
    # edges on pixel boundaries must give exact 0/1 despite round-off
    cov[cov > 1 - 1e-9] = 1.0
    cov[cov < 1e-9] = 0.0
    return cov


def _periodic_coverage(centres: np.ndarray, d: float, period: float, lo: float, hi: float):
    """Coverage of a periodic grid by ``[lo, hi]`` including its periodic images."""
    cov = np.zeros_like(centres)
    for k in (-1, 0, 1):
        cov += interval_coverage(centres, d, lo + k * period, hi + k * period)
    return np.minimum(cov, 1.0)


def rect_coverage(rect: Rect, grid: Grid, periodic: bool = True) -> np.ndarray:
    """Exact area fraction of every pixel covered by ``rect`` (shape ``(ny, nx)``)."""
    if periodic:
        cx = _periodic_coverage(grid.x, grid.dx, grid.width, rect.x0, rect.x1)
        cy = _periodic_coverage(grid.y, grid.dy, grid.height, rect.y0, rect.y1)
    else:
        cx = interval_coverage(grid.x, grid.dx, rect.x0, rect.x1)
        cy = interval_coverage(grid.y, grid.dy, rect.y0, rect.y1)
    return cy[:, None] * cx[None, :]


def rasterize(rects: Iterable[Rect], grid: Grid, periodic: bool = True) -> np.ndarray:
    """Area-weighted raster of the union of ``rects`` in ``[0, 1]``.

    Overlaps are clipped at 1, which is exact when the rectangles overlap on
    whole pixels (all procedural patterns are snapped to the design grid).
    """
    out = np.zeros(grid.shape)
    for r in rects:
        out += rect_coverage(r, grid, periodic)
    return np.clip(out, 0.0, 1.0)


def bounding_box(rects: Iterable[Rect]) -> Rect:
    rects = list(rects)
    return Rect(
        min(r.x0 for r in rects),
        max(r.x1 for r in rects),
        min(r.y0 for r in rects),
        max(r.y1 for r in rects),
    )


def total_area(rects: Iterable[Rect], grid: Grid) -> float:
    """Area of the union, measured on the raster [m^2]."""
    return float(rasterize(rects, grid).sum() * grid.pixel_area)


def from_image(img: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Binary target from a grey-scale image (``1`` = cleared). Accepts any shape."""
    a = np.asarray(img, dtype=float)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=-1)
    if a.max() > 1:
        a = a / 255.0
    return (a >= threshold).astype(float)


def fine_grid(grid: Grid, factor: int) -> Grid:
    """Grid covering the same tile with ``factor`` times smaller pixels."""
    return Grid(grid.nx * factor, grid.ny * factor, grid.dx / factor, grid.dy / factor)


def resample_nearest(a: np.ndarray, factor: int) -> np.ndarray:
    """Up-sample a pixel raster onto :func:`fine_grid` keeping its geometry exact.

    With the pixel-centred convention (origin at index ``n//2``), coarse pixel
    ``j`` maps onto fine pixels ``f*j - (f-1)/2 ... f*j + (f-1)/2``, which is a
    block only for odd ``f``; even factors would shift the pattern by a
    fraction of a pixel and are rejected.
    """
    if factor < 1 or factor % 2 == 0:
        raise ValueError("up-sampling factor must be odd (pixel-centred grids)")
    out = np.repeat(np.repeat(a, factor, axis=0), factor, axis=1)
    h = (factor - 1) // 2
    shifts = tuple((factor * n) // 2 - factor * (n // 2) - h for n in a.shape)
    return np.roll(out, shifts, axis=(0, 1))
