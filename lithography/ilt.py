"""Pixel-based inverse lithography (ILT) with an exact adjoint gradient.

Objective (manual, section "inverse design")::

    L(m) = sum_c w_c mean[(C_beta,c(m) - T)^2] + alpha TV_eps(m) + gamma mean[m (1 - m)]

* ``m`` in [0, 1]: continuous mask transmission on the simulation grid.
  It is parametrised by design variables ``theta`` in [0, 1] (initialised
  from the target ``T``) through a *filter-and-project* map borrowed from
  topology optimisation::

      m = sigmoid(kappa (G_r * theta - 1/2)),

  where ``G_r`` is a Gaussian of width ``filter_sigma``. The filter sets a
  minimum length scale (thin slivers and pinholes cannot form, which keeps
  the binarised mask close to the mask rules) and ``kappa``, raised during the
  run, drives ``m`` towards 0/1. ``filter_sigma = 0`` and ``kappa_end = 0``
  give plain pixel ILT on ``m = theta``.
* Corner ``c = (focus, relative dose, weight)``; weights sum to one.
* ``C_beta,c = sigmoid(beta (D_c I_b(m; focus_c) - E_th))``.
* ``TV_eps = mean sqrt(|grad m|^2 + eps^2)`` (smoothed total variation).

The gradient is assembled by hand: the resist VJP, then the SOCS imaging VJP
(:meth:`lithography.imaging.Imager.aerial_vjp`), then the regulariser terms.
It is checked against central finite differences and against PyTorch
autograd (:mod:`lithography.torch_model`). Updates are projected Adam steps
(``theta <- clip(theta - lr * Adam(g), 0, 1)``) with the resist steepness
``beta`` and the projection steepness ``kappa`` raised geometrically. The
result is thresholded at 0.5, cleaned with mask-rule opening/closing, and
always re-evaluated with the *hard* resist model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .imaging import Imager
from .metrics import mrc, mrc_cleanup
from .resist import ResistModel


@dataclass(frozen=True)
class Corner:
    focus: float = 0.0
    dose: float = 1.0  # relative to the resist model's nominal dose
    weight: float = 1.0


def default_corners(focus: float = 50e-9, dose: float = 0.05) -> list[Corner]:
    """Nominal (weight 0.5) plus four focus/dose corners (0.125 each).

    ``-focus`` corners are omitted: for real masks and inversion-symmetric
    sources the paraxial image is even in defocus, so they would duplicate the
    ``+focus`` ones (verified in the validation suite).
    """
    return [
        Corner(0.0, 1.0, 0.5),
        Corner(0.0, 1 - dose, 0.125),
        Corner(0.0, 1 + dose, 0.125),
        Corner(focus, 1 - dose, 0.125),
        Corner(focus, 1 + dose, 0.125),
    ]


@dataclass
class ILTConfig:
    iterations: int = 150
    lr: float = 0.05
    beta_start: float = 20.0
    beta_end: float = 80.0
    tv_weight: float = 0.002
    bin_weight: float = 0.02
    tv_eps: float = 1e-2
    filter_sigma: float = 10e-9
    kappa_start: float = 4.0
    kappa_end: float = 32.0
    corners: list[Corner] = field(default_factory=lambda: [Corner()])
    min_width: float = 40e-9
    min_space: float = 40e-9
    cleanup: bool = True
    max_evaluations: int | None = None


def tv_and_grad(m: np.ndarray, eps: float) -> tuple[float, np.ndarray]:
    """Smoothed periodic total variation and its gradient."""
    gx = np.roll(m, -1, axis=1) - m
    gy = np.roll(m, -1, axis=0) - m
    n = np.sqrt(gx**2 + gy**2 + eps**2)
    N = m.size
    ux, uy = gx / n, gy / n
    grad = (-ux - uy + np.roll(ux, 1, axis=1) + np.roll(uy, 1, axis=0)) / N
    return float(n.mean()), grad


def design_map(theta: np.ndarray, imager: Imager, sigma: float, kappa: float):
    """``m(theta)`` (filter and project) and the map ``dL/dm -> dL/dtheta``."""
    from .resist import ResistModel as _RM
    from .resist import sigmoid

    blur = (lambda a: a) if sigma <= 0 else (lambda a: _RM(diffusion=sigma).blur(a, imager.grid))
    if kappa <= 0:
        return theta, (lambda G: G)
    f = blur(theta)
    m = sigmoid(kappa * (f - 0.5))

    def vjp(G: np.ndarray) -> np.ndarray:
        return blur(G * kappa * m * (1 - m))

    return m, vjp


def loss_and_grad(
    m: np.ndarray,
    target: np.ndarray,
    imager: Imager,
    resist: ResistModel,
    cfg: ILTConfig,
    beta: float,
) -> tuple[float, np.ndarray, dict]:
    """Objective value, exact gradient and its parts for mask ``m``."""
    g = imager.grid
    wsum = sum(c.weight for c in cfg.corners)
    total = 0.0
    grad = np.zeros_like(m)
    parts = {"fidelity": 0.0}
    by_focus: dict[float, list[Corner]] = {}
    for c in cfg.corners:
        by_focus.setdefault(float(c.focus), []).append(c)
    for focus, cs in by_focus.items():
        I, vjp_img = imager.aerial_vjp(m, focus)
        G_I = np.zeros_like(I)
        for c in cs:
            r = resist.with_dose(resist.dose * c.dose)
            C, vjp_res = r.soft_vjp(I, g, beta)
            diff = C - target
            w = c.weight / wsum
            total += w * float(np.mean(diff**2))
            G_I += vjp_res(w * 2 * diff / m.size)
        grad += vjp_img(G_I)
    parts["fidelity"] = total
    if cfg.tv_weight:
        tv, gtv = tv_and_grad(m, cfg.tv_eps)
        total += cfg.tv_weight * tv
        grad += cfg.tv_weight * gtv
        parts["tv"] = tv
    if cfg.bin_weight:
        b = float(np.mean(m * (1 - m)))
        total += cfg.bin_weight * b
        grad += cfg.bin_weight * (1 - 2 * m) / m.size
        parts["binary"] = b
    return total, grad, parts


@dataclass
class ILTResult:
    mask_continuous: np.ndarray
    mask_binary: np.ndarray  # thresholded (and cleaned if requested)
    history: list[dict]
    evaluations: int
    runtime: float
    mrc_before_cleanup: dict
    mrc_after: dict


def run_ilt(
    imager: Imager,
    target: np.ndarray,
    resist: ResistModel,
    cfg: ILTConfig | None = None,
    init: np.ndarray | None = None,
    callback=None,
) -> ILTResult:
    """Projected-Adam ILT on the filtered/projected parametrisation (see module docstring)."""
    cfg = cfg or ILTConfig()
    t0 = time.perf_counter()
    theta = np.array(target if init is None else init, dtype=float)
    mom = np.zeros_like(theta)
    vel = np.zeros_like(theta)
    b1, b2, eps = 0.9, 0.999, 1e-8
    n_focus = len({float(c.focus) for c in cfg.corners})
    per_iter = 2 * n_focus  # one forward image + one adjoint per focus
    hist = []
    n_eval = 0
    budget = cfg.max_evaluations if cfg.max_evaluations is not None else 10**9
    n = max(1, cfg.iterations - 1)
    rb = (cfg.beta_end / cfg.beta_start) ** (1 / n)
    rk = (cfg.kappa_end / cfg.kappa_start) ** (1 / n) if cfg.kappa_end > 0 else 1.0
    m = theta
    for it in range(cfg.iterations):
        if n_eval + per_iter > budget:
            break
        beta = cfg.beta_start * rb**it
        kappa = cfg.kappa_start * rk**it if cfg.kappa_end > 0 else 0.0
        m, vjp_m = design_map(theta, imager, cfg.filter_sigma, kappa)
        L, gm, parts = loss_and_grad(m, target, imager, resist, cfg, beta)
        gr = vjp_m(gm)
        n_eval += per_iter
        mom = b1 * mom + (1 - b1) * gr
        vel = b2 * vel + (1 - b2) * gr**2
        mh = mom / (1 - b1 ** (it + 1))
        vh = vel / (1 - b2 ** (it + 1))
        theta = np.clip(theta - cfg.lr * mh / (np.sqrt(vh) + eps), 0.0, 1.0)
        hist.append(
            {"iter": it, "loss": L, "beta": beta, "kappa": kappa, "evaluations": n_eval, **parts}
        )
        if callback is not None:
            callback(hist[-1], m)
    kappa = cfg.kappa_end if cfg.kappa_end > 0 else 0.0
    m, _ = design_map(theta, imager, cfg.filter_sigma, kappa)
    mb = (m > 0.5).astype(float)
    before = mrc(mb, imager.grid, cfg.min_width, cfg.min_space)
    if cfg.cleanup and before["violations"]:
        mb = mrc_cleanup(mb, imager.grid, cfg.min_width, cfg.min_space)
    after = mrc(mb, imager.grid, cfg.min_width, cfg.min_space)
    return ILTResult(m, mb, hist, n_eval, time.perf_counter() - t0, before, after)
