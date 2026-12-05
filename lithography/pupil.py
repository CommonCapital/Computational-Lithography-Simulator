"""Projection pupil ``P(fx, fy)`` with defocus and Zernike aberrations.

``P = circ(f lambda / NA) * exp(i phi_defocus) * exp(i 2 pi W(rho, theta))``

* Paraxial defocus (manual convention): ``phi = -pi lambda dz (fx^2 + fy^2)``.
* "Exact" defocus: ``phi = 2 pi dz (sqrt(1/lambda^2 - f^2) - 1/lambda)``, the
  angular-spectrum transfer function of the Optical Diffraction Simulator
  (optics-diffraction) without its constant
  ``exp(i k dz)``.
* ``W = sum_j c_j Z_j`` with RMS-normalised Noll Zernikes from optics-diffraction
  (``optics.zernike``), ``c_j`` in waves.

All frequencies are in 1/m on the wafer side; ``dz`` in metres.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from optics.zernike import zernike

DEFOCUS_MODELS = ("paraxial", "exact")


@dataclass(frozen=True)
class Optics:
    """Projection optics: wavelength [m], numerical aperture, defocus model, aberrations."""

    wavelength: float = 193e-9
    NA: float = 0.85
    defocus_model: str = "paraxial"
    zernike: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0 < self.NA < 1):
            raise ValueError("dry projection optics need 0 < NA < 1")
        if self.wavelength <= 0:
            raise ValueError("wavelength must be positive")
        if self.defocus_model not in DEFOCUS_MODELS:
            raise ValueError(f"defocus_model must be one of {DEFOCUS_MODELS}")

    @property
    def cutoff(self) -> float:
        """Coherent cut-off frequency ``NA / lambda`` [1/m]."""
        return self.NA / self.wavelength

    def rayleigh_cd(self, k1: float) -> float:
        """``CD = k1 lambda / NA`` [m]."""
        return k1 * self.wavelength / self.NA

    def rayleigh_dof(self, k2: float) -> float:
        """``DOF = k2 lambda / NA^2`` [m]."""
        return k2 * self.wavelength / self.NA**2

    def key(self) -> tuple:
        return (self.wavelength, self.NA, self.defocus_model, tuple(sorted(self.zernike.items())))


def pupil(optics: Optics, fx: np.ndarray, fy: np.ndarray, focus: float = 0.0) -> np.ndarray:
    """Complex pupil sampled at frequencies ``(fx, fy)`` (broadcastable) [1/m]."""
    f2 = fx**2 + fy**2
    rho2 = f2 / optics.cutoff**2
    inside = rho2 <= 1.0 + 1e-12
    phase = np.zeros(np.broadcast(fx, fy).shape)
    if focus != 0.0:
        if optics.defocus_model == "paraxial":
            phase = -np.pi * optics.wavelength * focus * f2
        else:
            kz = np.sqrt(np.maximum(1.0 / optics.wavelength**2 - f2, 0.0))
            phase = 2 * np.pi * focus * (kz - 1.0 / optics.wavelength)
    if optics.zernike:
        rho = np.sqrt(rho2)
        theta = np.arctan2(fy, fx)
        for j, c in optics.zernike.items():
            phase = phase + 2 * np.pi * float(c) * zernike(int(j), rho, theta, clip=False)
    return np.where(inside, np.exp(1j * phase), 0.0)


def pixel_factor(fx: np.ndarray, fy: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Fourier factor of one ``dx x dy`` pixel, ``sinc(fx dx) sinc(fy dy)``.

    A raster of constant pixels is a sum of shifted rectangles, so its exact
    Fourier-series coefficients are the DFT coefficients times this factor
    (no aliasing). Including it makes images independent of the pixel size
    for any pixel-aligned mask.
    """
    return np.sinc(fx * dx) * np.sinc(fy * dy)
