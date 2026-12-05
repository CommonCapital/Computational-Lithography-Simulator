"""Contour metrology: edges, EPE, CD, NILS, IoU, topology, mask complexity and MRC.

Targets are binary rasters (``1`` = cleared) whose edges lie on pixel
boundaries (patterns are snapped to the design grid). Printed edges are found
on the *latent image* ``V = D I_b - E_th`` along lines normal to the target
edges:

* EPE sites use piecewise-cubic interpolation of ``V`` (error ~ dx^4 * V'''';
  measured below 1e-3 nm, see the validation suite).
* CD sites use exact band-limited (trigonometric) interpolation of the full
  periodic cut line; the aerial image is band-limited to
  ``2 (1 + sigma) NA / lambda``, far below the grid Nyquist frequency.

Sign conventions
----------------
``EPE > 0``: the printed (cleared) region extends **outside** the target edge.
A site with no printed edge within the search window is *missing*: it gets
``EPE = +window`` if the resist is cleared at the target edge (bridging /
oversize) and ``-window`` otherwise (feature not printed).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from optics import Grid
from scipy import ndimage

# ====================================================================== edges


@dataclass
class EdgeRun:
    """A maximal straight piece of target boundary.

    ``orient = "v"``: vertical edge on the pixel boundary left of column
    ``line``; positions along it are rows ``start ... start+length-1`` (mod ny).
    ``orient = "h"``: horizontal edge above row ``line``; positions are columns.
    ``normal``: +1 if the outward normal of the cleared region points to
    +x (v) / +y (h), else -1. ``closed`` runs wrap around the tile (no corners).
    """

    orient: str
    line: int
    start: int
    length: int
    normal: int
    closed: bool = False


def _runs_1d(flag: np.ndarray, sign: np.ndarray) -> list[tuple[int, int, int, bool]]:
    """Maximal periodic runs of ``flag`` with constant ``sign``: (start, length, sign, closed)."""
    n = len(flag)
    if not flag.any():
        return []
    if flag.all() and (sign == sign[0]).all():
        return [(0, n, int(sign[0]), True)]
    # start scanning just after a break so that no run is split by the wrap
    brk = [i for i in range(n) if not flag[i] or sign[i] != sign[i - 1] or not flag[i - 1]]
    s0 = brk[0]
    out = []
    i = 0
    while i < n:
        k = (s0 + i) % n
        if not flag[k]:
            i += 1
            continue
        L = 1
        while i + L < n:
            k2 = (s0 + i + L) % n
            if not flag[k2] or sign[k2] != sign[k]:
                break
            L += 1
        out.append((k, L, int(sign[k]), False))
        i += L
    return out


def edge_runs(target: np.ndarray) -> list[EdgeRun]:
    """All straight boundary runs of a binary raster (periodic tile)."""
    T = target > 0.5
    runs: list[EdgeRun] = []
    left = np.roll(T, 1, axis=1)  # T[:, j-1]
    for j in range(T.shape[1]):
        flag = T[:, j] != left[:, j]
        if flag.any():
            sign = np.where(T[:, j], -1, 1)  # cleared on the right -> outward is -x
            for s, L, nrm, closed in _runs_1d(flag, sign):
                runs.append(EdgeRun("v", j, s, L, nrm, closed))
    up = np.roll(T, 1, axis=0)  # T[i-1, :]
    for i in range(T.shape[0]):
        flag = T[i, :] != up[i, :]
        if flag.any():
            sign = np.where(T[i, :], -1, 1)
            for s, L, nrm, closed in _runs_1d(flag, sign):
                runs.append(EdgeRun("h", i, s, L, nrm, closed))
    return runs


def edge_coordinate(run: EdgeRun, grid: Grid) -> float:
    """Physical position of the run's boundary line [m]."""
    if run.orient == "v":
        return float(grid.x[0] + (run.line - 0.5) * grid.dx)
    return float(grid.y[0] + (run.line - 0.5) * grid.dy)


@dataclass
class EdgeSamples:
    """EPE measurement sites (one per array element)."""

    orient: np.ndarray  # 0 = vertical edge (normal along x), 1 = horizontal
    along: np.ndarray  # coordinate along the edge [m]
    edge: np.ndarray  # target edge coordinate along the normal [m]
    normal: np.ndarray  # +1 / -1
    run: np.ndarray  # index of the EdgeRun
    fragment: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))

    def __len__(self) -> int:
        return len(self.edge)

    def subset(self, keep: np.ndarray) -> EdgeSamples:
        frag = self.fragment[keep] if len(self.fragment) else self.fragment
        return EdgeSamples(
            self.orient[keep],
            self.along[keep],
            self.edge[keep],
            self.normal[keep],
            self.run[keep],
            frag,
        )


def edge_samples(
    target: np.ndarray,
    grid: Grid,
    step: float = 10e-9,
    corner_exclusion: float = 40e-9,
    runs: list[EdgeRun] | None = None,
) -> EdgeSamples:
    """Sites every ``step`` along every edge, at least ``corner_exclusion`` from corners.

    Sites sit at pixel centres along the edge. Runs shorter than twice the
    exclusion keep a single site at their middle, so every edge (e.g. a line
    end) is measured at least once.
    """
    runs = edge_runs(target) if runs is None else runs
    o, a, e, nrm, rid = [], [], [], [], []
    for r_i, r in enumerate(runs):
        d_along = grid.dy if r.orient == "v" else grid.dx
        n_along = grid.ny if r.orient == "v" else grid.nx
        axis = grid.y if r.orient == "v" else grid.x
        stride = max(1, int(round(step / d_along)))
        if r.closed:
            idx = np.arange(0, r.length, stride)
        else:
            excl = corner_exclusion / d_along  # in pixels from the corner line
            centres = np.arange(r.length) + 0.5  # distance of pixel centres from start corner
            ok = (centres >= excl) & (r.length - centres >= excl)
            idx = np.nonzero(ok)[0][::stride]
            if len(idx) == 0:
                idx = np.array([r.length // 2])
        pos = (r.start + idx) % n_along
        o += [0 if r.orient == "v" else 1] * len(pos)
        a += list(axis[pos])
        e += [edge_coordinate(r, grid)] * len(pos)
        nrm += [r.normal] * len(pos)
        rid += [r_i] * len(pos)
    return EdgeSamples(
        np.array(o, dtype=int),
        np.array(a, float),
        np.array(e, float),
        np.array(nrm, dtype=int),
        np.array(rid, dtype=int),
    )


# ======================================================================= EPE


def _cubic_root(vm, v0, v1, v2, t0, iters: int = 5):
    """Root in [0, 1] of the cubic through (-1, vm), (0, v0), (1, v1), (2, v2)."""
    c0 = v0
    c1 = -vm / 3 - v0 / 2 + v1 - v2 / 6
    c2 = vm / 2 - v0 + v1 / 2
    c3 = -vm / 6 + v0 / 2 - v1 / 2 + v2 / 6
    t = t0
    for _ in range(iters):
        p = c0 + t * (c1 + t * (c2 + t * c3))
        dp = c1 + t * (2 * c2 + 3 * t * c3)
        safe = np.where(np.abs(dp) > 1e-300, dp, 1e-300)
        t = np.clip(t - p / safe, 0.0, 1.0)
    return t, c1 + t * (2 * c2 + 3 * t * c3)


def epe(
    V: np.ndarray,
    grid: Grid,
    samples: EdgeSamples,
    window: float = 50e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Signed EPE [m] at every site, and a boolean *missing* flag.

    ``V`` is the latent image (positive = cleared) on ``grid``; sites may come
    from a coarser grid of the same tile.
    """
    out = np.zeros(len(samples))
    missing = np.zeros(len(samples), dtype=bool)
    for o in (0, 1):
        sel = np.nonzero(samples.orient == o)[0]
        if len(sel) == 0:
            continue
        if o == 0:  # vertical edges: profiles are rows, normal along x
            d_n, n_n, d_a, n_a = grid.dx, grid.nx, grid.dy, grid.ny
            Vt = V
        else:
            d_n, n_n, d_a, n_a = grid.dy, grid.ny, grid.dx, grid.nx
            Vt = V.T
        rows = (np.round(samples.along[sel] / d_a).astype(int) + n_a // 2) % n_a
        ce = samples.edge[sel] / d_n + n_n // 2  # fractional index of the edge
        c0 = np.floor(ce).astype(int)
        W = int(np.ceil(window / d_n))
        offs = np.arange(-W - 1, W + 3)  # one extra point each side for the cubic
        cols = (c0[:, None] + offs[None, :]) % n_n
        P = Vt[rows[:, None], cols]  # (n, 2W+4)
        a, b = P[:, :-1], P[:, 1:]
        nrm = samples.normal[sel][:, None]
        falling = (a >= 0) & (b < 0)
        rising = (a < 0) & (b >= 0)
        valid = np.where(nrm > 0, falling, rising)
        valid[:, 0] = False
        valid[:, -1] = False
        k = np.arange(1, P.shape[1] - 2)  # pairs (k, k+1) with neighbours k-1, k+2
        vm, v0, v1, v2 = P[:, k - 1], P[:, k], P[:, k + 1], P[:, k + 2]
        t0 = np.clip(v0 / np.where(v0 != v1, v0 - v1, 1.0), 0, 1)
        t, _ = _cubic_root(vm, v0, v1, v2, t0)
        pos = (c0[:, None] + offs[k][None, :] + t - n_n // 2) * d_n  # physical coordinate
        dist = (pos - samples.edge[sel][:, None]) * nrm
        ok = valid[:, k] & (np.abs(dist) <= window)
        big = np.where(ok, np.abs(dist), np.inf)
        best = np.argmin(big, axis=1)
        found = np.isfinite(big[np.arange(len(sel)), best])
        val = dist[np.arange(len(sel)), best]
        # missing: decide by the latent value at the target edge
        v_edge = Vt[rows, np.round(ce).astype(int) % n_n]
        val = np.where(found, val, np.where(v_edge >= 0, window, -window))
        out[sel] = val
        missing[sel] = ~found
    return out, missing


def epe_stats(e: np.ndarray, missing: np.ndarray | None = None) -> dict:
    """RMS, mean, 95th-percentile and max absolute EPE [nm] plus missing count."""
    a = np.abs(e) * 1e9
    return {
        "epe_rms_nm": float(np.sqrt(np.mean((e * 1e9) ** 2))) if len(e) else 0.0,
        "epe_mean_nm": float(np.mean(e) * 1e9) if len(e) else 0.0,
        "epe_p95_nm": float(np.percentile(a, 95)) if len(e) else 0.0,
        "epe_max_nm": float(a.max()) if len(e) else 0.0,
        "epe_missing": int(missing.sum()) if missing is not None else 0,
        "epe_sites": len(e),
    }


# ======================================================================== CD


@dataclass(frozen=True)
class CDSite:
    """Critical-dimension cut line.

    ``axis = "x"`` measures a width along x on the row through ``(cx, cy)``.
    ``tone = "cleared"`` measures the cleared feature containing the centre;
    ``"remaining"`` measures the resist feature (e.g. a line between spaces).
    """

    name: str
    cx: float
    cy: float
    axis: str
    target: float
    tone: str = "cleared"


def fourier_eval(p: np.ndarray, t: np.ndarray, deriv: bool = False) -> np.ndarray:
    """Band-limited interpolation of periodic samples ``p`` at fractional indices ``t``."""
    n = len(p)
    F = np.fft.fft(p) / n
    k = np.fft.fftfreq(n) * n
    if n % 2 == 0:
        F[n // 2] = 0.0  # Nyquist term (zero for band-limited images)
    ph = np.exp(2j * np.pi * np.outer(np.atleast_1d(t), k) / n)
    if deriv:
        return (ph @ (F * 2j * np.pi * k / n)).real
    return (ph @ F).real


def profile_crossings(v: np.ndarray, exact: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """All zero crossings of a periodic profile: fractional indices and slopes."""
    n = len(v)
    a, b = v, np.roll(v, -1)
    idx = np.nonzero(((a >= 0) & (b < 0)) | ((a < 0) & (b >= 0)))[0]
    if len(idx) == 0:
        return np.zeros(0), np.zeros(0)
    vm, v0, v1, v2 = v[(idx - 1) % n], v[idx], v[(idx + 1) % n], v[(idx + 2) % n]
    t0 = np.clip(v0 / np.where(v0 != v1, v0 - v1, 1.0), 0, 1)
    t, slope = _cubic_root(vm, v0, v1, v2, t0)
    x = idx + t
    if exact:
        for _ in range(4):
            f = fourier_eval(v, x)
            df = fourier_eval(v, x, deriv=True)
            x = x - f / np.where(np.abs(df) > 1e-300, df, 1e-300)
        slope = fourier_eval(v, x, deriv=True)
    return x, slope


def measure_cd(
    V: np.ndarray, grid: Grid, site: CDSite, I: np.ndarray | None = None, exact: bool = True
) -> dict:
    """CD [m] at a site; with the aerial image ``I`` also the NILS at both edges."""
    if site.axis == "x":
        r = int(round(site.cy / grid.dy)) + grid.ny // 2
        v = V[r % grid.ny, :]
        prof_I = None if I is None else I[r % grid.ny, :]
        d, n, c = grid.dx, grid.nx, site.cx / grid.dx + grid.nx // 2
    else:
        r = int(round(site.cx / grid.dx)) + grid.nx // 2
        v = V[:, r % grid.nx]
        prof_I = None if I is None else I[:, r % grid.nx]
        d, n, c = grid.dy, grid.ny, site.cy / grid.dy + grid.ny // 2
    sign = 1.0 if site.tone == "cleared" else -1.0
    vc = sign * fourier_eval(v, np.array([c]))[0] if exact else sign * v[int(round(c)) % n]
    res = {"name": site.name, "cd": 0.0, "missing": False, "bridged": False, "nils": np.nan}
    if vc < 0:
        res["missing"] = True
        return res
    xs, _ = profile_crossings(v, exact)
    if len(xs) < 2:
        res["bridged"] = True
        res["cd"] = n * d
        return res
    rel = (xs - c + n / 2) % n - n / 2  # signed distance to the centre, periodic
    # nearest crossing on each side; when every crossing lies on one side (the feature
    # covers most of the period), the bracketing edge is reached by wrapping around
    left = rel[rel < 0].max() if np.any(rel < 0) else rel.max() - n
    right = rel[rel >= 0].min() if np.any(rel >= 0) else rel.min() + n
    res["cd"] = float((right - left) * d)
    if prof_I is not None:
        xl, xr = c + left, c + right
        g = np.abs(fourier_eval(prof_I, np.array([xl, xr]), deriv=True)) / d
        val = fourier_eval(prof_I, np.array([xl, xr]))
        res["nils"] = float(np.mean(site.target * g / val))
    return res


# ================================================== area, topology, complexity


def iou(printed: np.ndarray, target: np.ndarray) -> float:
    """Intersection over union of two binary rasters."""
    P, T = printed > 0.5, target > 0.5
    u = np.logical_or(P, T).sum()
    return float(np.logical_and(P, T).sum() / u) if u else 1.0


def topology(printed: np.ndarray, target: np.ndarray) -> dict:
    """Component matching: missing features, bridges and extra (side-lobe) prints."""
    P, T = printed > 0.5, target > 0.5
    lt, nt = ndimage.label(T)
    lp, npr = ndimage.label(P)
    missing = bridges = 0
    for k in range(1, nt + 1):
        hits = np.unique(lp[(lt == k) & P])
        if len(hits) == 0:
            missing += 1
    for k in range(1, npr + 1):
        hits = np.unique(lt[(lp == k) & T])
        if len(hits) > 1:
            bridges += 1
    extra = sum(1 for k in range(1, npr + 1) if not np.any(T[lp == k]))
    return {
        "n_target": int(nt),
        "n_printed": int(npr),
        "missing": int(missing),
        "bridges": int(bridges),
        "extra": int(extra),
        "ok": bool(missing == 0 and bridges == 0 and extra == 0 and npr == nt),
    }


def vertex_count(mask: np.ndarray) -> int:
    """Number of polygon vertices of a binary Manhattan raster (periodic)."""
    B = (mask > 0.5).astype(np.int8)
    s = B + np.roll(B, 1, 0) + np.roll(B, 1, 1) + np.roll(np.roll(B, 1, 0), 1, 1)
    diag = (s == 2) & (B == np.roll(np.roll(B, 1, 0), 1, 1)) & (B != np.roll(B, 1, 0))
    return int(np.sum((s == 1) | (s == 3)) + 2 * np.sum(diag))


def mrc(mask: np.ndarray, grid: Grid, min_width: float, min_space: float) -> dict:
    """Manhattan mask-rule check with square structuring elements.

    Width violations: parts of features removed by an opening with a
    ``min_width`` square. Space violations: gaps filled by a closing with a
    ``min_space`` square. Counted as connected regions.
    """
    B = (mask > 0.5).astype(np.uint8)
    kw = max(1, int(round(min_width / grid.dx)))
    ks = max(1, int(round(min_space / grid.dx)))
    opened = ndimage.grey_opening(B, size=(kw, kw), mode="wrap")
    closed = ndimage.grey_closing(B, size=(ks, ks), mode="wrap")
    w_viol = ndimage.label((B == 1) & (opened == 0))[1]
    s_viol = ndimage.label((B == 0) & (closed == 1))[1]
    return {
        "width_violations": int(w_viol),
        "space_violations": int(s_viol),
        "violations": int(w_viol + s_viol),
    }


def mrc_cleanup(mask: np.ndarray, grid: Grid, min_width: float, min_space: float, rounds=10):
    """Remove width/space violations by alternating opening and closing.

    Returns the iterate with the fewest violations (opening and closing can
    undo each other's work, e.g. on shapes that touch only at a corner).
    """
    B = (mask > 0.5).astype(np.uint8)
    kw = max(1, int(round(min_width / grid.dx)))
    ks = max(1, int(round(min_space / grid.dx)))
    best, n_best = B, mrc(B, grid, min_width, min_space)["violations"]
    for _ in range(rounds):
        B = ndimage.grey_opening(B, size=(kw, kw), mode="wrap")
        B = ndimage.grey_closing(B, size=(ks, ks), mode="wrap")
        n = mrc(B, grid, min_width, min_space)["violations"]
        if n < n_best:
            best, n_best = B, n
        if n == 0:
            break
    return best.astype(float)
