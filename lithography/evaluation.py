"""Common evaluation of any mask on a finer grid and a denser focus-dose sweep.

The manual requires that optimised masks are judged on a finer grid and a
denser process window than used for optimisation, and always with the hard
(threshold) resist. :class:`Evaluator` images masks on a grid with ``factor``
times smaller pixels (odd factor, so pixel-aligned geometry is preserved
exactly) using the accurate SOCS setting, and reports:

* nominal EPE statistics (RMS, P95, max, missing sites), CD error per site,
  IoU and topology;
* the focus x dose pass map (every CD site within +-10 %, no missing
  edge, correct topology), its pass fraction and the depth of focus at
  nominal dose; the stricter pass fractions with every edge site within
  5 nm and 10 nm; the mean PV band (edge spread over focus +-75 nm and dose
  +-5 %);
* mask complexity (polygon vertices) and mask-rule violations.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from optics import Grid

from .geometry import fine_grid
from .imaging import Imager
from .metrics import (
    CDSite,
    edge_samples,
    epe,
    epe_stats,
    iou,
    measure_cd,
    mrc,
    topology,
    vertex_count,
)
from .process_window import epe_sweep
from .pupil import Optics
from .resist import ResistModel
from .source import SourcePoints


@dataclass
class EvalSettings:
    factor: int = 3
    focus: np.ndarray = field(default_factory=lambda: np.linspace(-150e-9, 150e-9, 13))
    dose: np.ndarray = field(default_factory=lambda: np.linspace(0.9, 1.1, 11))
    cd_tol: float = 0.10
    epe_tols: tuple = (5e-9, 10e-9)
    window: float = 50e-9
    epe_step: float = 10e-9
    corner_exclusion: float = 40e-9
    min_width: float = 40e-9
    min_space: float = 40e-9
    kernel_tol: float = 1e-2


def dof_at_nominal(focus: np.ndarray, passed_nominal: np.ndarray) -> float:
    """Length of the contiguous passing focus range that contains best focus [m]."""
    i0 = int(np.argmin(np.abs(focus)))
    if not passed_nominal[i0]:
        return 0.0
    lo = hi = i0
    while lo - 1 >= 0 and passed_nominal[lo - 1]:
        lo -= 1
    while hi + 1 < len(focus) and passed_nominal[hi + 1]:
        hi += 1
    return float(focus[hi] - focus[lo])


class Evaluator:
    """Fine-grid, hard-resist evaluation shared by every method."""

    def __init__(
        self,
        grid: Grid,
        optics: Optics,
        source: SourcePoints,
        resist: ResistModel,
        settings: EvalSettings | None = None,
    ) -> None:
        self.settings = settings or EvalSettings()
        self.coarse = grid
        self.grid = fine_grid(grid, self.settings.factor)
        self.resist = resist
        self.imager = Imager(self.grid, optics, source, kernel_tol=self.settings.kernel_tol)

    def evaluate(
        self, mask: np.ndarray, target: np.ndarray, sites: list[CDSite], sweep: bool = True
    ) -> dict:
        """Metrics of ``mask`` against ``target`` (both on the fine grid)."""
        s, g, R = self.settings, self.grid, self.resist
        t0 = time.perf_counter()
        samples = edge_samples(target, g, s.epe_step, s.corner_exclusion)
        I = self.imager.aerial(mask, 0.0)
        V = R.latent(I, g)
        e, miss = epe(V, g, samples, s.window)
        out = epe_stats(e, miss)
        printed = V >= 0
        out["iou"] = iou(printed, target)
        topo = topology(printed, target)
        out["topology_ok"] = topo["ok"]
        out["missing_features"] = topo["missing"]
        out["bridges"] = topo["bridges"]
        out["extra_prints"] = topo["extra"]
        cd_err = []
        for site in sites:
            r = measure_cd(V, g, site, I)
            err = np.nan if (r["missing"] or r["bridged"]) else (r["cd"] - site.target) * 1e9
            out[f"cd_err_{site.name}_nm"] = err
            out[f"nils_{site.name}"] = r["nils"]
            cd_err.append(err)
        out["cd_err_max_nm"] = (
            float(np.nanmax(np.abs(cd_err))) if np.isfinite(cd_err).any() else np.nan
        )
        m = mrc(mask, g, s.min_width, s.min_space)
        out["mrc_violations"] = m["violations"]
        out["vertices"] = vertex_count(mask)
        out["mask_area_um2"] = float((mask > 0.5).sum() * g.pixel_area * 1e12)
        if sweep:
            sw = epe_sweep(
                self.imager, mask, target, samples, R, s.focus, s.dose, sites, s.cd_tol, s.window
            )
            out["pw_pass_fraction"] = sw.pass_fraction
            for tol in s.epe_tols:
                out[f"pw_pass_epe{int(round(tol * 1e9))}"] = float(sw.passed_epe(tol).mean())
            j1 = int(np.argmin(np.abs(s.dose - 1.0)))
            out["dof_nominal_nm"] = dof_at_nominal(s.focus, sw.passed[:, j1]) * 1e9
            out["pvband_nm"] = sw.pv_band() * 1e9
            out["_sweep"] = sw
        out["eval_seconds"] = time.perf_counter() - t0
        return out
