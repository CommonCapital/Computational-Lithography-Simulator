"""Partially coherent imaging: Abbe source integration and its exact SOCS form.

Abbe (manual formulation)
-------------------------
For each incoherent source point ``s`` with weight ``w_s``::

    A_s = IFFT[ P(f + s) S(f) FFT(M) ],      I = sum_s w_s |A_s|^2 / I_clear

``P(f + s)`` is the pupil seen by the tilted plane wave; it equals the manual's
``M exp(i 2 pi s x)`` form up to a phase ramp that cancels in ``|A_s|^2`` (and is
exact even when ``s`` is not on the FFT frequency grid). ``S(f)`` is the pixel
factor (:func:`lithography.pupil.pixel_factor`), and ``I_clear`` is the
intensity of a clear mask, so a clear field images to 1.

Hopkins / SOCS
--------------
Stack the source points into ``Q[s, f] = sqrt(w_s) P(f + s)`` over the
frequencies ``f`` that any shifted pupil reaches. Then
``I = || Q m(x) ||^2`` with ``m_f(x) = S(f) M^(f) e^{i 2 pi f x}``, and the SVD
``Q = U Sigma V^H`` gives the *sum of coherent systems*::

    I = sum_k sigma_k^2 |IFFT[ V^H_k(f) S(f) FFT(M) ]|^2 / I_clear

With every singular value kept this is Abbe rewritten exactly (checked to
round-off). Truncating to the ``K`` largest ``sigma_k^2`` is the optimal
rank-``K`` approximation of the transmission cross-coefficient
``TCC = Q^H Q``; ``K`` is chosen from the discarded fraction of its trace.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.fft as sfft
from optics import Grid

from .pupil import Optics, pixel_factor, pupil
from .source import SourcePoints

_WORKERS = -1


def fft2(a: np.ndarray) -> np.ndarray:
    return sfft.fft2(a, workers=_WORKERS)


def ifft2(a: np.ndarray) -> np.ndarray:
    return sfft.ifft2(a, workers=_WORKERS)


def grid_frequencies(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """FFT-ordered frequency axes ``(fx (nx,), fy (ny,))`` [1/m]."""
    return np.fft.fftfreq(grid.nx, grid.dx), np.fft.fftfreq(grid.ny, grid.dy)


@dataclass
class Kernels:
    """SOCS kernels for one focus, stored on their frequency support only.

    ``weights (K,)``; ``Hs (K, n_support)`` holds the kernel spectra at the
    flat FFT-order indices ``idx`` (everything else is zero), which keeps the
    cache small on fine grids.
    """

    focus: float
    weights: np.ndarray
    Hs: np.ndarray
    idx: np.ndarray
    shape: tuple[int, int]
    discarded: float  # fraction of the TCC trace that was dropped

    @property
    def count(self) -> int:
        return len(self.weights)

    @property
    def H(self) -> np.ndarray:
        """Dense kernel spectra ``(K, ny, nx)`` in FFT order."""
        out = np.zeros((self.count, self.shape[0] * self.shape[1]), dtype=complex)
        out[:, self.idx] = self.Hs
        return out.reshape((self.count,) + self.shape)


class Imager:
    """Aerial-image engine for one grid, optics and source.

    Parameters
    ----------
    grid : simulation grid (periodic tile).
    optics : wavelength, NA, defocus model, aberrations.
    source : discrete source points.
    pixel_correction : include the pixel factor ``S(f)`` (default ``True``).
    kernel_tol : largest discarded fraction of the TCC trace for SOCS.
    max_kernels : optional hard cap on ``K``.
    """

    def __init__(
        self,
        grid: Grid,
        optics: Optics,
        source: SourcePoints,
        pixel_correction: bool = True,
        kernel_tol: float = 1e-2,
        max_kernels: int | None = None,
    ) -> None:
        self.grid = grid
        self.optics = optics
        self.source = source
        self.pixel_correction = pixel_correction
        self.kernel_tol = float(kernel_tol)
        self.max_kernels = max_kernels
        fx, fy = grid_frequencies(grid)
        self._FX, self._FY = np.meshgrid(fx, fy)
        if pixel_correction:
            self._S = pixel_factor(self._FX, self._FY, grid.dx, grid.dy)
        else:
            self._S = np.ones(grid.shape)
        self._sx, self._sy = source.frequencies(optics.wavelength, optics.NA)
        self._cache: dict[float, Kernels] = {}
        nyq = 1 / (2 * max(grid.dx, grid.dy))
        reach = optics.cutoff + np.max(np.hypot(self._sx, self._sy))
        if reach >= nyq:
            raise ValueError(
                f"pixel too coarse: pupil reaches {reach * 1e-6:.2f} 1/um, Nyquist is "
                f"{nyq * 1e-6:.2f} 1/um"
            )
        # Clear-field normalisation: M = 1 -> only f = 0 survives.
        p0 = pupil(optics, self._sx, self._sy, 0.0)
        self.clear_intensity = float(np.sum(source.w * np.abs(p0) ** 2))
        if self.clear_intensity <= 0:
            raise ValueError("no source point lies inside the pupil (dark-field source)")

    # ------------------------------------------------------------- spectra
    def spectrum(self, mask: np.ndarray) -> np.ndarray:
        """``FFT(M) * S``: the mask spectrum including the pixel factor."""
        if mask.shape != self.grid.shape:
            raise ValueError(f"mask shape {mask.shape} != grid shape {self.grid.shape}")
        return fft2(mask) * self._S

    # ----------------------------------------------------------------- Abbe
    def abbe(self, mask: np.ndarray, focus: float = 0.0, chunk: int = 16) -> np.ndarray:
        """Reference Abbe image: one IFFT per source point."""
        Mh = self.spectrum(mask)
        I = np.zeros(self.grid.shape)
        sx, sy, w = self._sx, self._sy, self.source.w
        for a in range(0, len(w), chunk):
            b = slice(a, a + chunk)
            P = pupil(
                self.optics,
                self._FX[None] + sx[b, None, None],
                self._FY[None] + sy[b, None, None],
                focus,
            )
            A = ifft2(P * Mh[None])
            I += np.tensordot(w[b], np.abs(A) ** 2, axes=1)
        return I / self.clear_intensity

    def abbe_tilted(self, mask: np.ndarray, focus: float = 0.0) -> np.ndarray:
        """The manual's literal form ``I = sum_s w_s |IFFT[P FFT(M e^{i2pi s.x})]|^2``.

        Exact only when every ``s`` lies on the FFT frequency grid (otherwise
        the tilted mask is not periodic on the tile) and without the pixel
        factor; used to check :meth:`abbe`.
        """
        X, Y = self.grid.mesh()
        P = pupil(self.optics, self._FX, self._FY, focus)
        I = np.zeros(self.grid.shape)
        for sx, sy, w in zip(self._sx, self._sy, self.source.w, strict=True):
            Ms = mask * np.exp(2j * np.pi * (sx * X + sy * Y))
            I += w * np.abs(ifft2(P * fft2(Ms))) ** 2
        return I / self.clear_intensity

    # ----------------------------------------------------------------- SOCS
    def kernels(self, focus: float = 0.0) -> Kernels:
        """SOCS kernels for ``focus`` (cached)."""
        focus = float(focus)
        if focus in self._cache:
            return self._cache[focus]
        r = self.optics.cutoff + np.max(np.hypot(self._sx, self._sy))
        support = np.hypot(self._FX, self._FY) <= r * (1 + 1e-9)
        fx, fy = self._FX[support], self._FY[support]
        Q = pupil(
            self.optics, fx[None, :] + self._sx[:, None], fy[None, :] + self._sy[:, None], focus
        )
        Q *= np.sqrt(self.source.w)[:, None]  # the pixel factor is applied in spectrum()
        _, sv, Vh = np.linalg.svd(Q, full_matrices=False)
        lam = sv**2
        total = lam.sum()
        tail = np.cumsum(lam[::-1])[::-1] / total  # tail[k] = fraction in kernels k..end
        K = int(np.searchsorted(-tail, -self.kernel_tol, side="left"))
        K = max(1, K)
        if self.max_kernels is not None:
            K = min(K, int(self.max_kernels))
        discarded = float(tail[K]) if K < len(lam) else 0.0
        kern = Kernels(
            focus,
            lam[:K] / self.clear_intensity,
            np.ascontiguousarray(Vh[:K]),
            np.flatnonzero(support),
            self.grid.shape,
            discarded,
        )
        self._cache[focus] = kern
        return kern

    def _fields(self, kern: Kernels, Mh_flat: np.ndarray, sl: slice) -> np.ndarray:
        Hs = kern.Hs[sl]
        F = np.zeros((Hs.shape[0], Mh_flat.size), dtype=complex)
        F[:, kern.idx] = Hs * Mh_flat[kern.idx][None]
        return ifft2(F.reshape((Hs.shape[0],) + self.grid.shape))

    def fields(self, mask: np.ndarray, focus: float = 0.0) -> tuple[np.ndarray, Kernels]:
        """Coherent fields ``A_k`` of every SOCS kernel, shape ``(K, ny, nx)``."""
        kern = self.kernels(focus)
        return self._fields(kern, self.spectrum(mask).ravel(), slice(None)), kern

    def aerial(self, mask: np.ndarray, focus: float = 0.0, method: str = "socs") -> np.ndarray:
        """Normalised aerial image ``I(x, y)`` (clear field = 1)."""
        if method == "abbe":
            return self.abbe(mask, focus)
        if method != "socs":
            raise ValueError("method must be 'socs' or 'abbe'")
        kern = self.kernels(focus)
        Mh = self.spectrum(mask).ravel()
        chunk = max(1, 2**22 // Mh.size)  # bound the transient memory (~64 MB)
        I = np.zeros(self.grid.shape)
        for a in range(0, kern.count, chunk):
            A = self._fields(kern, Mh, slice(a, a + chunk))
            I += np.tensordot(kern.weights[a : a + chunk], A.real**2 + A.imag**2, axes=1)
        return I

    def aerial_vjp(self, mask: np.ndarray, focus: float = 0.0):
        """Image and its vector-Jacobian product ``G -> dL/dM`` for real masks.

        With ``I = sum_k l_k |A_k|^2`` and ``A_k = IFFT(H_k S FFT(M))``::

            dL/dM = 2 Re IFFT[ S sum_k l_k conj(H_k) FFT(G A_k) ],   G = dL/dI
        """
        A, kern = self.fields(mask, focus)
        I = np.tensordot(kern.weights, A.real**2 + A.imag**2, axes=1)

        def vjp(G: np.ndarray) -> np.ndarray:
            B = fft2(G[None] * A).reshape(kern.count, -1)[:, kern.idx]
            acc = np.zeros(G.size, dtype=complex)
            acc[kern.idx] = np.tensordot(kern.weights, np.conj(kern.Hs) * B, axes=1)
            return 2 * ifft2(acc.reshape(G.shape) * self._S).real

        return I, vjp


def coherent_image(grid: Grid, optics: Optics, mask: np.ndarray, focus: float = 0.0, **kw):
    """Convenience: on-axis coherent image ``|IFFT[P FFT(M)]|^2``."""
    from .source import SourcePoints

    src = SourcePoints(np.zeros(1), np.zeros(1), np.ones(1))
    return Imager(grid, optics, src, **kw).aerial(mask, focus)
