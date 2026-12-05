"""Baseline edge-based (model-based) OPC.

1. Cut every straight target edge into fragments of about ``fragment_length``.
2. Each fragment carries a bias ``b`` (outward > 0); the mask is the target
   plus/minus an area-weighted strip of width ``|b|`` along the fragment.
3. Each iteration images the mask at nominal focus and dose, measures the EPE
   at every fragment's control point and updates ``b <- b - damping * EPE / s``.
   The per-fragment sensitivity ``s = dEPE/db`` (the local MEEF) comes from one
   extra simulation with all biases moved by ``delta``.
4. A step that increases the loss (mean squared EPE over all evaluation
   sites) is reverted and the damping halved. Biases are clamped so that each
   fragment keeps the minimum width inside and the minimum space outside
   (half of each budget per side), and to ``|b| <= max_bias``.

The cost is counted in *image evaluations* (one aerial image at one focus).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from optics import Grid

from .geometry import Rect, rect_coverage
from .imaging import Imager
from .metrics import EdgeRun, EdgeSamples, edge_coordinate, edge_runs, edge_samples, epe
from .resist import ResistModel


@dataclass
class Fragments:
    """Edge fragments in physical coordinates (arrays of equal length)."""

    orient: np.ndarray  # 0 = vertical edge, 1 = horizontal edge
    edge: np.ndarray  # coordinate of the edge line [m]
    normal: np.ndarray  # +1 / -1, outward
    a0: np.ndarray  # along-edge interval [m]
    a1: np.ndarray
    lo: np.ndarray  # allowed bias range [m]
    hi: np.ndarray

    def __len__(self) -> int:
        return len(self.edge)

    def control_points(self) -> EdgeSamples:
        mid = (self.a0 + self.a1) / 2
        idx = np.arange(len(self))
        return EdgeSamples(self.orient, mid, self.edge, self.normal, idx, idx)


def _free_length(T: np.ndarray, r: int, c: int, axis: int, step: int, value: bool) -> int:
    """Pixels from (r, c) moving by ``step`` along ``axis`` while ``T == value``."""
    n = T.shape[axis]
    k = 0
    while k < n:
        rr, cc = (r, (c + step * (k + 1)) % n) if axis == 1 else ((r + step * (k + 1)) % n, c)
        if bool(T[rr, cc]) != value:
            break
        k += 1
    return k + 1  # include the starting pixel


def make_fragments(
    target: np.ndarray,
    grid: Grid,
    fragment_length: float = 40e-9,
    min_width: float = 40e-9,
    min_space: float = 40e-9,
    max_bias: float = 40e-9,
) -> Fragments:
    """Fragment every straight boundary run of a pixel-aligned target."""
    T = target > 0.5
    out = {k: [] for k in ("orient", "edge", "normal", "a0", "a1", "lo", "hi")}
    for run in edge_runs(T):
        run: EdgeRun
        d_along = grid.dy if run.orient == "v" else grid.dx
        n_along = grid.ny if run.orient == "v" else grid.nx
        axis_vals = grid.y if run.orient == "v" else grid.x
        nf = max(1, int(np.floor(run.length * d_along / fragment_length + 1e-9)))
        cuts = np.round(np.linspace(0, run.length, nf + 1)).astype(int)
        e = edge_coordinate(run, grid)
        for k in range(nf):
            p0, p1 = cuts[k], cuts[k + 1]
            if p1 <= p0:
                continue
            a0 = axis_vals[(run.start + p0) % n_along] - d_along / 2
            a0 = a0 if run.start + p0 < n_along else a0 + n_along * d_along
            a1 = a0 + (p1 - p0) * d_along
            # local width (inside) and gap (outside) at the fragment middle
            mid = (run.start + (p0 + p1) // 2) % n_along
            if run.orient == "v":
                inside_c = run.line if run.normal < 0 else run.line - 1
                r, c, axis = mid, inside_c % grid.nx, 1
                d_n = grid.dx
            else:
                inside_r = run.line if run.normal < 0 else run.line - 1
                r, c, axis = inside_r % grid.ny, mid, 0
                d_n = grid.dy
            step_in = -run.normal
            width = _free_length(T, r, c, axis, step_in, True) * d_n
            if axis == 1:
                cout = (c + run.normal) % grid.nx
                gap = _free_length(T, r, cout, 1, run.normal, False) * d_n
            else:
                rout = (r + run.normal) % grid.ny
                gap = _free_length(T, rout, c, 0, run.normal, False) * d_n
            out["orient"].append(0 if run.orient == "v" else 1)
            out["edge"].append(e)
            out["normal"].append(run.normal)
            out["a0"].append(a0)
            out["a1"].append(a1)
            out["lo"].append(-min(max_bias, max(0.0, (width - min_width) / 2)))
            out["hi"].append(min(max_bias, max(0.0, (gap - min_space) / 2)))
    return Fragments(
        *(
            np.array(out[k], dtype=int if k in ("orient", "normal") else float)
            for k in ("orient", "edge", "normal", "a0", "a1", "lo", "hi")
        )
    )


def fragment_mask(target: np.ndarray, grid: Grid, frags: Fragments, bias: np.ndarray):
    """Target raster (on ``grid``) with every fragment moved by its bias."""
    M = np.array(target, dtype=float)
    for o, e, n, a0, a1, b in zip(
        frags.orient, frags.edge, frags.normal, frags.a0, frags.a1, bias, strict=True
    ):
        if abs(b) < 1e-15:
            continue
        lo, hi = sorted((e, e + n * b))
        r = Rect(lo, hi, a0, a1) if o == 0 else Rect(a0, a1, lo, hi)
        cov = rect_coverage(r, grid)
        M += cov if b > 0 else -cov
    return np.clip(M, 0.0, 1.0)


@dataclass
class OPCResult:
    bias: np.ndarray
    mask: np.ndarray
    fragments: Fragments
    history: list[dict] = field(default_factory=list)
    evaluations: int = 0
    runtime: float = 0.0


def run_opc(
    imager: Imager,
    target: np.ndarray,
    resist: ResistModel,
    fragment_length: float = 40e-9,
    iterations: int = 30,
    damping: float = 0.7,
    delta: float = 2e-9,
    sens_clip: tuple[float, float] = (0.2, 4.0),
    tol: float = 0.25e-9,
    min_width: float = 40e-9,
    min_space: float = 40e-9,
    max_bias: float = 40e-9,
    max_evaluations: int | None = None,
    eval_samples: EdgeSamples | None = None,
    window: float = 50e-9,
    callback=None,
) -> OPCResult:
    """Iterative edge-based OPC at nominal focus and dose (see module docstring)."""
    t0 = time.perf_counter()
    g = imager.grid
    frags = make_fragments(target, g, fragment_length, min_width, min_space, max_bias)
    ctrl = frags.control_points()
    samples = eval_samples if eval_samples is not None else edge_samples(target, g)
    budget = max_evaluations if max_evaluations is not None else 10**9
    n_eval = 0

    def evaluate(b):
        nonlocal n_eval
        M = fragment_mask(target, g, frags, b)
        V = resist.latent(imager.aerial(M), g)
        n_eval += 1
        e_c, _ = epe(V, g, ctrl, window)
        e_s, miss = epe(V, g, samples, window)
        return M, e_c, float(np.mean(e_s**2)), int(miss.sum())

    bias = np.zeros(len(frags))
    M, e_c, loss, miss = evaluate(bias)
    hist = [
        {
            "iter": 0,
            "loss": loss,
            "epe_rms_nm": np.sqrt(loss) * 1e9,
            "max_ctrl_nm": float(np.abs(e_c).max()) * 1e9,
            "missing": miss,
            "evaluations": n_eval,
            "damping": damping,
        }
    ]
    sens = np.ones(len(frags))
    for it in range(1, iterations + 1):
        if n_eval + 2 > budget or np.abs(e_c).max() < tol:
            break
        _, e_d, _, _ = evaluate(np.clip(bias + delta, frags.lo, frags.hi))
        moved = np.clip(bias + delta, frags.lo, frags.hi) - bias
        ok = np.abs(moved) > 1e-12
        s = np.ones(len(frags))
        s[ok] = (e_d[ok] - e_c[ok]) / moved[ok]
        sens = np.clip(np.where(ok, s, sens), *sens_clip)
        cand = np.clip(bias - damping * e_c / sens, frags.lo, frags.hi)
        Mc, e_cc, loss_c, miss_c = evaluate(cand)
        if loss_c <= loss:
            bias, M, e_c, loss, miss = cand, Mc, e_cc, loss_c, miss_c
        else:
            damping *= 0.5
        hist.append(
            {
                "iter": it,
                "loss": loss,
                "epe_rms_nm": np.sqrt(loss) * 1e9,
                "max_ctrl_nm": float(np.abs(e_c).max()) * 1e9,
                "missing": miss,
                "evaluations": n_eval,
                "damping": damping,
            }
        )
        if callback is not None:
            callback(hist[-1], M)
        if damping < 1e-3:
            break
    return OPCResult(bias, M, frags, hist, n_eval, time.perf_counter() - t0)
