"""Dose anchoring, focus-exposure sweeps and process-window analysis.

Dose convention
---------------
The manual starts from ``E_th = 0.5`` at relative dose 1. With a clear-field
normalisation a 1:1 grating never reaches 0.5 (its peak is ~0.49 at
NA 0.85, sigma 0.5), so - as is standard - the nominal dose is *anchored*:
``D_0`` is the dose-to-size of a reference feature at best focus, and sweeps
use the relative dose ``D / D_0``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from optics import Grid
from scipy.optimize import brentq

from .imaging import Imager
from .metrics import CDSite, EdgeSamples, epe, measure_cd, topology
from .resist import ResistModel


def level_to_size(I: np.ndarray, grid: Grid, site: CDSite) -> float:
    """Aerial-image level at which the CD at ``site`` equals its target."""

    def f(level: float) -> float:
        r = measure_cd(I - level, grid, site)
        if r["missing"]:
            return -site.target  # the measured feature vanished: CD = 0
        return r["cd"] - site.target

    lo, hi = float(I.min()) + 1e-9, float(I.max()) - 1e-9
    return brentq(f, lo, hi, xtol=1e-14, rtol=1e-12)


def dose_to_size(I: np.ndarray, grid: Grid, site: CDSite, resist: ResistModel) -> float:
    """Dose ``D_0`` that prints ``site`` at its target CD (``E_th / level``)."""
    return resist.threshold / level_to_size(I, grid, site)


def anchored(resist: ResistModel, imager: Imager, mask: np.ndarray, site: CDSite) -> ResistModel:
    """Copy of ``resist`` with the dose set to the dose-to-size of ``site`` at best focus."""
    I = resist.blur(imager.aerial(mask, 0.0), imager.grid)
    return resist.with_dose(dose_to_size(I, imager.grid, site, resist))


# ------------------------------------------------------------- CD sweeps (1D)
@dataclass
class CDSweep:
    focus: np.ndarray  # (nf,) [m]
    dose: np.ndarray  # (nd,) relative dose
    cd: np.ndarray  # (nf, nd) [m]; nan where missing / bridged
    nils: np.ndarray  # (nf,) at nominal dose
    target: float

    def in_spec(self, tol: float = 0.10) -> np.ndarray:
        return np.abs(self.cd - self.target) <= tol * self.target


def cd_sweep(
    imager: Imager,
    mask: np.ndarray,
    site: CDSite,
    resist: ResistModel,
    focus: np.ndarray,
    rel_dose: np.ndarray,
) -> CDSweep:
    """CD at ``site`` over a focus x relative-dose grid (``resist.dose`` = nominal)."""
    g = imager.grid
    cd = np.full((len(focus), len(rel_dose)), np.nan)
    nils = np.full(len(focus), np.nan)
    for i, f in enumerate(focus):
        I = imager.aerial(mask, float(f))
        Ib = resist.blur(I, g)
        for j, d in enumerate(rel_dose):
            r = measure_cd(d * resist.dose * Ib - resist.threshold, g, site, I)
            if not (r["missing"] or r["bridged"]):
                cd[i, j] = r["cd"]
            if abs(d - 1) < 1e-12:
                nils[i] = r["nils"]
    return CDSweep(np.asarray(focus), np.asarray(rel_dose), cd, nils, site.target)


def dose_latitude(
    imager: Imager,
    mask: np.ndarray,
    site: CDSite,
    resist: ResistModel,
    focus: np.ndarray,
    tol: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact relative-dose limits ``(d_lo, d_hi)`` keeping CD within ``+-tol`` at each focus.

    CD is monotonic in dose, so each limit is the root of ``CD(d) = (1 +- tol) CD_0``
    (found on the band-limited cut line). ``nan`` where the window is empty.
    """
    g = imager.grid
    lo = np.full(len(focus), np.nan)
    hi = np.full(len(focus), np.nan)
    for i, f in enumerate(focus):
        Ib = resist.blur(imager.aerial(mask, float(f)), g)
        lim = []
        for cd_t in ((1 - tol) * site.target, (1 + tol) * site.target):
            s = CDSite(site.name, site.cx, site.cy, site.axis, cd_t, site.tone)
            try:
                lim.append(resist.threshold / level_to_size(Ib, g, s) / resist.dose)
            except ValueError:
                lim.append(np.nan)
        a, b = sorted(lim) if not np.isnan(lim).any() else (np.nan, np.nan)
        lo[i], hi[i] = a, b
    return lo, hi


def el_dof(focus: np.ndarray, d_lo: np.ndarray, d_hi: np.ndarray, el_levels: np.ndarray):
    """Depth of focus [m] available at each exposure latitude (fraction of nominal dose).

    For every contiguous focus interval the usable dose window is
    ``min(d_hi) - max(d_lo)``; the DOF at latitude ``EL`` is the widest
    interval whose window is at least ``EL``. Returns the DOF per level and
    the (EL, DOF) Pareto frontier: the largest DOF available at each latitude,
    sorted by increasing EL (DOF then decreases).
    """
    n = len(focus)
    best = np.zeros(len(el_levels))
    frontier = []
    for i in range(n):
        lo, hi = -np.inf, np.inf
        for j in range(i, n):
            if np.isnan(d_lo[j]):
                break
            lo, hi = max(lo, d_lo[j]), min(hi, d_hi[j])
            el = hi - lo
            if el <= 0:
                break
            span = focus[j] - focus[i]
            frontier.append((el, span))
            best = np.where(el >= el_levels, np.maximum(best, span), best)
    pareto, top = [], -np.inf
    for el, span in sorted(frontier, key=lambda t: (-t[0], -t[1])):
        if span > top:  # keep points not dominated by a larger EL with at least this DOF
            if pareto and pareto[-1][0] - el < 1e-9:  # same EL up to round-off
                pareto[-1] = (pareto[-1][0], span)
            else:
                pareto.append((el, span))
            top = span
    return best, np.array(pareto[::-1]).reshape(-1, 2)


# ---------------------------------------------------------- EPE sweeps (2D)
@dataclass
class EPESweep:
    focus: np.ndarray
    dose: np.ndarray
    epe_max: np.ndarray  # (nf, nd) [m]
    epe_rms: np.ndarray
    topo_ok: np.ndarray  # (nf, nd) bool
    passed: np.ndarray  # (nf, nd) bool: the primary criterion (CD +-cd_tol, topology)
    epe_all: np.ndarray  # (n_edge_sites, nf, nd) [m]
    cd_all: np.ndarray  # (n_cd_sites, nf, nd) [m]; nan = missing / bridged
    cd_target: np.ndarray  # (n_cd_sites,) [m]

    @property
    def pass_fraction(self) -> float:
        return float(self.passed.mean())

    def passed_epe(self, tol: float) -> np.ndarray:
        """Stricter map: every edge site within ``tol`` and correct topology."""
        return self.topo_ok & (self.epe_max <= tol)

    def pv_band(self, focus_max: float = 75e-9, dose_tol: float = 0.05) -> float:
        """Mean process-variability band [m]: per site, the spread (max - min) of the
        printed edge over ``|focus| <= focus_max`` and ``|dose - 1| <= dose_tol``."""
        fi = np.abs(self.focus) <= focus_max + 1e-15
        di = np.abs(self.dose - 1) <= dose_tol + 1e-12
        e = self.epe_all[:, fi][:, :, di].reshape(self.epe_all.shape[0], -1)
        return float(np.mean(e.max(axis=1) - e.min(axis=1))) if len(e) else 0.0


def epe_sweep(
    imager: Imager,
    mask: np.ndarray,
    target: np.ndarray,
    samples: EdgeSamples,
    resist: ResistModel,
    focus: np.ndarray,
    rel_dose: np.ndarray,
    sites: list[CDSite] | None = None,
    cd_tol: float = 0.10,
    window: float = 50e-9,
) -> EPESweep:
    """Focus-exposure sweep of a 2D pattern.

    A condition passes (primary criterion) when every CD site is within
    ``+-cd_tol`` of its target, no edge site is missing and the printed
    topology matches the target. EPE maps are kept for stricter criteria
    (:meth:`EPESweep.passed_epe`) and the PV band.
    """
    g = imager.grid
    sites = sites or []
    shp = (len(focus), len(rel_dose))
    emax, erms = np.zeros(shp), np.zeros(shp)
    topo = np.zeros(shp, dtype=bool)
    eall = np.zeros((len(samples),) + shp)
    cdall = np.full((len(sites),) + shp, np.nan)
    for i, f in enumerate(focus):
        Ib = resist.blur(imager.aerial(mask, float(f)), g)
        for j, d in enumerate(rel_dose):
            V = d * resist.dose * Ib - resist.threshold
            e, miss = epe(V, g, samples, window)
            eall[:, i, j] = e
            emax[i, j] = np.abs(e).max() if len(e) else 0.0
            erms[i, j] = np.sqrt(np.mean(e**2)) if len(e) else 0.0
            topo[i, j] = topology(V >= 0, target)["ok"] and not miss.any()
            for k, site in enumerate(sites):
                r = measure_cd(V, g, site)
                if not (r["missing"] or r["bridged"]):
                    cdall[k, i, j] = r["cd"]
    tgt = np.array([s.target for s in sites])
    if len(sites):
        cd_ok = np.all(np.abs(cdall - tgt[:, None, None]) <= cd_tol * tgt[:, None, None], axis=0)
    else:
        cd_ok = np.ones(shp, dtype=bool)
    passed = topo & cd_ok
    return EPESweep(
        np.asarray(focus), np.asarray(rel_dose), emax, erms, topo, passed, eall, cdall, tgt
    )
