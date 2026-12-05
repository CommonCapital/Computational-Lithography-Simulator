"""Illumination sources (SourceSampler).

A source is a shape in the *pupil-normalised* plane ``(sigma_x, sigma_y)``,
where ``sigma = 1`` is the edge of the projection pupil. A source point at
``sigma`` illuminates the mask with a plane wave of transverse frequency
``s = sigma * NA / lambda``.

The continuous source is replaced by weighted points: the plane is cut into
square cells of side ``step`` (in sigma units), each cell becomes one point at
its centre, and its weight is the cell area that lies inside the shape
(estimated with ``sub x sub`` sub-samples). Weights are normalised to sum to 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHAPES = ("coherent", "disk", "annulus", "dipole", "quadrupole", "quasar")


@dataclass(frozen=True)
class SourceShape:
    """Illumination shape.

    Parameters
    ----------
    kind : one of ``SHAPES``.
    sigma : outer partial-coherence factor (disk, annulus, quasar outer radius).
    sigma_in : inner radius (annulus, quasar).
    pole_center, pole_radius : pole centre distance and radius (dipole, quadrupole).
    axis : ``"x"`` or ``"y"`` for the dipole orientation.
    opening_deg : angular opening of each quasar pole.
    """

    kind: str = "disk"
    sigma: float = 0.5
    sigma_in: float = 0.0
    pole_center: float = 0.6
    pole_radius: float = 0.2
    axis: str = "x"
    opening_deg: float = 30.0

    def __post_init__(self) -> None:
        if self.kind not in SHAPES:
            raise ValueError(f"unknown source kind {self.kind!r}; choose from {SHAPES}")
        if self.kind in ("disk", "annulus", "quasar") and not (0 < self.sigma <= 1.5):
            raise ValueError("sigma must be in (0, 1.5]")
        if self.kind in ("annulus", "quasar") and not (0 <= self.sigma_in < self.sigma):
            raise ValueError("need 0 <= sigma_in < sigma")
        if self.kind in ("dipole", "quadrupole") and (self.pole_radius <= 0):
            raise ValueError("pole_radius must be positive")

    @property
    def extent(self) -> float:
        """Largest |sigma| of the shape."""
        if self.kind == "coherent":
            return 0.0
        if self.kind in ("dipole", "quadrupole"):
            return self.pole_center + self.pole_radius
        return self.sigma

    def contains(self, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
        """Boolean membership of points ``(sx, sy)`` in sigma units."""
        r = np.hypot(sx, sy)
        k = self.kind
        if k == "coherent":
            return (sx == 0) & (sy == 0)
        if k == "disk":
            return r <= self.sigma
        if k == "annulus":
            return (r <= self.sigma) & (r >= self.sigma_in)
        if k == "dipole":
            c = self.pole_center
            if self.axis == "x":
                d1, d2 = np.hypot(sx - c, sy), np.hypot(sx + c, sy)
            else:
                d1, d2 = np.hypot(sx, sy - c), np.hypot(sx, sy + c)
            return (d1 <= self.pole_radius) | (d2 <= self.pole_radius)
        if k == "quadrupole":
            c, p = self.pole_center, self.pole_radius
            return (
                (np.hypot(sx - c, sy) <= p)
                | (np.hypot(sx + c, sy) <= p)
                | (np.hypot(sx, sy - c) <= p)
                | (np.hypot(sx, sy + c) <= p)
            )
        # quasar: four annular sectors centred on the diagonals
        ang = np.degrees(np.arctan2(sy, sx)) % 90.0
        in_ring = (r <= self.sigma) & (r >= self.sigma_in)
        return in_ring & (np.abs(ang - 45.0) <= self.opening_deg / 2)

    def area(self) -> float:
        """Exact area in sigma^2 units (0 for a coherent point)."""
        k = self.kind
        if k == "coherent":
            return 0.0
        if k == "disk":
            return np.pi * self.sigma**2
        if k == "annulus":
            return np.pi * (self.sigma**2 - self.sigma_in**2)
        if k == "dipole":
            return 2 * np.pi * self.pole_radius**2  # poles assumed disjoint
        if k == "quadrupole":
            return 4 * np.pi * self.pole_radius**2
        return 4 * np.radians(self.opening_deg) / 2 * (self.sigma**2 - self.sigma_in**2)


@dataclass(frozen=True)
class SourcePoints:
    """Discrete source: ``sigma`` coordinates and weights (``sum(w) == 1``)."""

    sx: np.ndarray
    sy: np.ndarray
    w: np.ndarray

    def __len__(self) -> int:
        return len(self.w)

    def frequencies(self, wavelength: float, NA: float) -> tuple[np.ndarray, np.ndarray]:
        """Transverse illumination frequencies ``s = sigma NA / lambda`` [1/m]."""
        k = NA / wavelength
        return self.sx * k, self.sy * k

    def is_symmetric(self, tol: float = 1e-12) -> bool:
        """True if the point set is invariant under ``sigma -> -sigma``."""
        a = np.round(np.c_[self.sx, self.sy, self.w] / tol).astype(np.int64)
        b = np.round(np.c_[-self.sx, -self.sy, self.w] / tol).astype(np.int64)
        return {tuple(r) for r in a} == {tuple(r) for r in b}


def sample(shape: SourceShape, step: float = 0.1, sub: int = 8) -> SourcePoints:
    """Cell-centred sampling with area weights (see module docstring).

    The cell lattice is centred on the origin (a cell centre sits at sigma = 0),
    which makes the point set symmetric under inversion for every built-in
    shape, so defocus behaves symmetrically (``I(+dz) = I(-dz)`` for real masks).
    """
    if shape.kind == "coherent":
        return SourcePoints(np.zeros(1), np.zeros(1), np.ones(1))
    if not (0 < step <= 1):
        raise ValueError("source step must be in (0, 1]")
    n = int(np.ceil(shape.extent / step)) + 1
    c = np.arange(-n, n + 1) * step
    CX, CY = np.meshgrid(c, c)
    u = (np.arange(sub) + 0.5) / sub - 0.5
    UX, UY = np.meshgrid(u * step, u * step)
    frac = shape.contains(CX[..., None, None] + UX, CY[..., None, None] + UY).mean(axis=(-1, -2))
    keep = frac > 0
    w = frac[keep]
    return SourcePoints(CX[keep].ravel(), CY[keep].ravel(), w / w.sum())


def from_config(cfg: dict) -> tuple[SourceShape, float]:
    """``(shape, step)`` from a config mapping such as ``{kind: disk, sigma: 0.5, step: 0.1}``."""
    cfg = dict(cfg or {})
    step = float(cfg.pop("step", 0.1))
    cfg.pop("sub", None)
    return SourceShape(**cfg), step
