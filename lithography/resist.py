"""Threshold resist models (positive tone: a pixel clears where the dose is high).

* Optional diffusion: ``I_b = G_sigma * I`` with a periodic Gaussian of standard
  deviation ``diffusion`` [m], ``G^(f) = exp(-2 pi^2 sigma^2 |f|^2)``.
* Hard model (evaluation): ``C = 1[D I_b >= E_th]``.
* Smooth model (optimisation): ``C_beta = sigmoid(beta (D I_b - E_th))``.

``D`` is the relative dose and ``E_th`` the clearing threshold in normalised
intensity units (clear field = 1). ``C = 1`` means **cleared**; targets use
the same convention.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from optics import Grid

from .imaging import fft2, grid_frequencies, ifft2


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically safe logistic function."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


@dataclass(frozen=True)
class ResistModel:
    """Threshold resist with optional Gaussian diffusion."""

    threshold: float = 0.5
    dose: float = 1.0
    diffusion: float = 0.0

    def __post_init__(self) -> None:
        if self.threshold <= 0 or self.dose <= 0:
            raise ValueError("threshold and dose must be positive")
        if self.diffusion < 0:
            raise ValueError("diffusion length must be >= 0")

    def with_dose(self, dose: float) -> ResistModel:
        return ResistModel(self.threshold, float(dose), self.diffusion)

    @property
    def level(self) -> float:
        """Aerial-image clearing level ``E_th / D`` (the printed contour)."""
        return self.threshold / self.dose

    def blur(self, I: np.ndarray, grid: Grid) -> np.ndarray:
        """Diffused image (identity when ``diffusion == 0``); self-adjoint."""
        if self.diffusion == 0:
            return I
        fx, fy = grid_frequencies(grid)
        G = np.exp(-2 * np.pi**2 * self.diffusion**2 * (fx[None, :] ** 2 + fy[:, None] ** 2))
        return ifft2(fft2(I) * G).real

    def latent(self, I: np.ndarray, grid: Grid) -> np.ndarray:
        """``D I_b - E_th``: positive where the resist clears."""
        return self.dose * self.blur(I, grid) - self.threshold

    def hard(self, I: np.ndarray, grid: Grid) -> np.ndarray:
        return (self.latent(I, grid) >= 0).astype(float)

    def soft(self, I: np.ndarray, grid: Grid, beta: float) -> np.ndarray:
        return sigmoid(beta * self.latent(I, grid))

    def soft_vjp(self, I: np.ndarray, grid: Grid, beta: float):
        """``C_beta`` and the map ``dL/dC -> dL/dI``."""
        C = self.soft(I, grid, beta)

        def vjp(G: np.ndarray) -> np.ndarray:
            return self.blur(G * beta * self.dose * C * (1 - C), grid)

        return C, vjp
