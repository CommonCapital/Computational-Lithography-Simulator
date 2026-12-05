"""Optional PyTorch implementation of the ILT objective (autograd cross-check).

The forward model (SOCS imaging, Gaussian diffusion, sigmoid resist,
regularisers, filter-and-project map) is rewritten with ``torch.fft`` so that
PyTorch's reverse-mode autodiff gives an independent gradient. The validation
suite compares it with the hand-written adjoint in :mod:`lithography.ilt`.
Install with ``pip install "litho-sim[torch]"``.
"""

from __future__ import annotations

import numpy as np

from .ilt import ILTConfig
from .imaging import Imager, grid_frequencies
from .resist import ResistModel

try:  # pragma: no cover - availability depends on the environment
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    HAVE_TORCH = False


def _gauss(imager: Imager, sigma: float):
    fx, fy = grid_frequencies(imager.grid)
    G = np.exp(-2 * np.pi**2 * sigma**2 * (fx[None, :] ** 2 + fy[:, None] ** 2))
    return torch.as_tensor(G, dtype=torch.float64)


def _blur(a, G):
    return torch.fft.ifft2(torch.fft.fft2(a) * G).real


def torch_loss_and_grad(
    theta: np.ndarray,
    target: np.ndarray,
    imager: Imager,
    resist: ResistModel,
    cfg: ILTConfig,
    beta: float,
    kappa: float,
) -> tuple[float, np.ndarray]:
    """Objective of :func:`lithography.ilt.run_ilt` at ``theta`` and its autograd gradient."""
    if not HAVE_TORCH:
        raise ImportError("PyTorch is not installed (pip install torch)")
    th = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    T = torch.as_tensor(target, dtype=torch.float64)
    S = torch.as_tensor(imager._S, dtype=torch.float64)
    # filter-and-project
    if kappa > 0:
        f = _blur(th, _gauss(imager, cfg.filter_sigma)) if cfg.filter_sigma > 0 else th
        m = torch.sigmoid(kappa * (f - 0.5))
    else:
        m = th
    Mh = torch.fft.fft2(m.to(torch.complex128)) * S
    wsum = sum(c.weight for c in cfg.corners)
    Gd = _gauss(imager, resist.diffusion) if resist.diffusion > 0 else None
    L = torch.zeros((), dtype=torch.float64)
    for c in cfg.corners:
        k = imager.kernels(c.focus)
        H = torch.as_tensor(k.H)
        w = torch.as_tensor(k.weights)
        A = torch.fft.ifft2(H * Mh[None])
        I = torch.tensordot(w, A.real**2 + A.imag**2, dims=1)
        if Gd is not None:
            I = _blur(I, Gd)
        C = torch.sigmoid(beta * (resist.dose * c.dose * I - resist.threshold))
        L = L + c.weight / wsum * torch.mean((C - T) ** 2)
    if cfg.tv_weight:
        gx = torch.roll(m, -1, dims=1) - m
        gy = torch.roll(m, -1, dims=0) - m
        L = L + cfg.tv_weight * torch.mean(torch.sqrt(gx**2 + gy**2 + cfg.tv_eps**2))
    if cfg.bin_weight:
        L = L + cfg.bin_weight * torch.mean(m * (1 - m))
    L.backward()
    return float(L.detach()), th.grad.detach().numpy()
