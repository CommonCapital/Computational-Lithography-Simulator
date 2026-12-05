"""Closed-form imaging references used by the validation suite.

Gratings
--------
A mask with Fourier-series coefficients ``c_n`` at frequencies ``n/p`` (along
x) images, for one source point ``s``, to::

    A_s(x) = sum_n c_n P(n/p + s) exp(i 2 pi n x / p)

(the tilt phase ``exp(i 2 pi s x)`` drops out of ``|A_s|^2``). A sinusoidal
amplitude mask ``a0 + a1 cos(2 pi x / p)`` has only three orders, which gives
exact two- and three-beam formulas.

Continuous disk source, three-beam grating, best focus
------------------------------------------------------
With orders 0 and +-1 and a source disk of radius ``r_s = sigma NA / lambda``
inside the pupil (``sigma < 1``), the zero order always passes. Order ``+1``
passes for source points inside the pupil shifted by ``-1/p``, so the weight
of every pair of orders is an area of overlap of circles. When the grating is
too fine to be imaged coherently (``1/p > NA / lambda``) the +1 and -1 orders
never pass together and the image is::

    I(x) = a0^2 + 2 F (a1/2)^2 + 2 a0 a1 F cos(2 pi x / p),
    F    = area(source disk ∩ pupil shifted by 1/p) / area(source disk).

The overlap area of two circles is elementary (:func:`circle_overlap`).
"""

from __future__ import annotations

import numpy as np

from .pupil import Optics, pupil


def circle_overlap(r1: float, r2: float, d: float) -> float:
    """Area of intersection of two circles with radii ``r1, r2`` and centre distance ``d``."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return np.pi * min(r1, r2) ** 2
    a1 = r1**2 * np.arccos((d**2 + r1**2 - r2**2) / (2 * d * r1))
    a2 = r2**2 * np.arccos((d**2 + r2**2 - r1**2) / (2 * d * r2))
    a3 = 0.5 * np.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    return float(a1 + a2 - a3)


def sinusoid_coherent(
    x: np.ndarray, a0: float, a1: float, pitch: float, optics: Optics, focus: float = 0.0
) -> np.ndarray:
    """On-axis coherent image of ``a0 + a1 cos(2 pi x/p)`` (unnormalised clear field = 1)."""
    f = 1.0 / pitch
    p1 = complex(pupil(optics, np.array(f), np.array(0.0), focus))
    p0 = complex(pupil(optics, np.array(0.0), np.array(0.0), focus))
    A = a0 * p0 + a1 * p1 * np.cos(2 * np.pi * f * x)
    return np.abs(A) ** 2


def sinusoid_disk_source(
    x: np.ndarray, a0: float, a1: float, pitch: float, optics: Optics, sigma: float
) -> np.ndarray:
    """Best-focus image of the sinusoidal grating under a *continuous* disk source."""
    if not (0 < sigma < 1):
        raise ValueError("formula assumes 0 < sigma < 1")
    na = optics.cutoff
    rs = sigma * na
    f = 1.0 / pitch
    if f <= na:
        raise ValueError("formula needs 1/p > NA/lambda (the +1 and -1 orders never both pass)")
    F = circle_overlap(rs, na, f) / (np.pi * rs**2)
    return a0**2 + 2 * F * (a1 / 2) ** 2 + 2 * a0 * a1 * F * np.cos(2 * np.pi * f * x)


def grating_orders(
    coeffs: dict[int, complex],
    pitch: float,
    x: np.ndarray,
    optics: Optics,
    sx: np.ndarray,
    sy: np.ndarray,
    w: np.ndarray,
    focus: float = 0.0,
) -> np.ndarray:
    """Partially coherent image of a 1D grating from its diffraction orders.

    ``coeffs[n]`` is the Fourier coefficient at ``n / pitch``; ``(sx, sy, w)``
    are source frequencies [1/m] and weights. Normalised to the clear field.
    """
    I = np.zeros_like(x, dtype=float)
    clear = 0.0
    for s_x, s_y, ws in zip(sx, sy, w, strict=True):
        A = np.zeros_like(x, dtype=complex)
        for n, c in coeffs.items():
            P = complex(pupil(optics, np.array(n / pitch + s_x), np.array(s_y), focus))
            A += c * P * np.exp(2j * np.pi * n * x / pitch)
        I += ws * np.abs(A) ** 2
        clear += ws * abs(complex(pupil(optics, np.array(s_x), np.array(s_y), 0.0))) ** 2
    return I / clear


def binary_grating_coeffs(open_width: float, pitch: float, n_max: int, centre: float = 0.0):
    """Fourier coefficients of a 0/1 grating.

    The openings have width ``open_width`` and are centred at ``centre``.
    """
    out = {}
    for n in range(-n_max, n_max + 1):
        c = open_width / pitch * np.sinc(n * open_width / pitch)
        out[n] = c * np.exp(-2j * np.pi * n * centre / pitch)
    return out
