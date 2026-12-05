"""Forward simulation pipeline: image a pattern, measure it and sweep focus and dose.

``python -m lithography simulate --config configs/duv.yaml`` runs
:func:`run_simulation` and writes to the output directory:

* ``fields.h5`` - target, mask, aerial image, latent image, printed pattern
  and the aerial-image focus stack;
* ``metrics.csv`` - nominal CD / NILS per site, EPE statistics, IoU, topology;
* ``fem.csv`` - CD (or EPE) over the focus-exposure matrix;
* ``process_window.csv`` - dose limits per focus and the EL-DOF frontier;
* ``run.json`` - configuration, measured summary and provenance;
* PNG figures (summary, source, profile, Bossung, FEM, EL-DOF).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .io import run_metadata, save_csv, save_h5, save_json
from .metrics import edge_samples, epe, epe_stats, iou, measure_cd, topology
from .model import build
from .process_window import cd_sweep, dose_latitude, el_dof, epe_sweep

NM = 1e-9


def _sweep_axes(cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = cfg.get("sweep", {})
    f0, f1, nf = s.get("focus_nm", [-150, 150, 13])
    d0, d1, nd = s.get("dose", [0.9, 1.1, 21])
    fine = s.get("focus_fine_nm", [-150, 150, 61])
    return (
        np.linspace(f0, f1, int(nf)) * NM,
        np.linspace(d0, d1, int(nd)),
        np.linspace(fine[0], fine[1], int(fine[2])) * NM,
    )


def run_simulation(cfg: dict, out_dir: str | Path | None = None, plots: bool = True) -> dict:
    """Run the forward model described by ``cfg``; return a summary dictionary."""
    t0 = time.perf_counter()
    S = build(cfg)
    g, im, R = S.grid, S.imager, S.resist
    target = S.target
    mask = target.copy()
    focus, dose, focus_fine = _sweep_axes(cfg)

    I = im.aerial(mask, 0.0)
    V = R.latent(I, g)
    printed = (V >= 0).astype(float)
    summary: dict = {
        "pattern": S.pattern.name,
        "grid": [g.nx, g.ny, g.dx],
        "source_points": len(S.source),
        "socs_kernels": im.kernels(0.0).count,
        "socs_discarded": im.kernels(0.0).discarded,
        "dose_nominal": R.dose,
        "clearing_level": R.level,
        "k1": (S.pattern.sites[0].target if S.pattern.sites else np.nan)
        * S.optics.NA
        / S.optics.wavelength,
        "I_max": float(I.max()),
        "I_min": float(I.min()),
        "iou": iou(printed, target),
        "topology_ok": topology(printed, target)["ok"],
    }
    rows = []
    for site in S.pattern.sites:
        r = measure_cd(V, g, site, I)
        rows.append(
            {
                "site": site.name,
                "target_nm": site.target / NM,
                "cd_nm": r["cd"] / NM,
                "error_nm": (r["cd"] - site.target) / NM,
                "nils": r["nils"],
                "missing": r["missing"],
                "bridged": r["bridged"],
            }
        )
    is_grating = S.pattern.family == "line_space"
    if not is_grating:
        samples = edge_samples(target, g)
        e, miss = epe(V, g, samples)
        summary.update(epe_stats(e, miss))
    summary["sites"] = rows

    # ---- process window -------------------------------------------------
    fem_rows, pw_rows = [], []
    sweep = lat = None
    frontier = np.zeros((0, 2))
    if S.pattern.sites:
        site = S.pattern.sites[0]
        sweep = cd_sweep(im, mask, site, R, focus, dose)
        for i, f in enumerate(focus):
            for j, d in enumerate(dose):
                fem_rows.append({"focus_nm": f / NM, "rel_dose": d, "cd_nm": sweep.cd[i, j] / NM})
        tol = float(cfg.get("process_window", {}).get("cd_tol", 0.10))
        lo, hi = dose_latitude(im, mask, site, R, focus_fine, tol)
        lat = (lo, hi)
        el_levels = np.array([0.0, 0.05, 0.08, 0.10])
        dof, frontier = el_dof(focus_fine, lo, hi, el_levels)
        for f, a, b in zip(focus_fine, lo, hi, strict=True):
            pw_rows.append({"focus_nm": f / NM, "dose_lo": a, "dose_hi": b})
        summary["dof_nm"] = {
            f"EL>={int(e * 100)}%": float(d / NM) for e, d in zip(el_levels, dof, strict=True)
        }
        j1 = int(np.argmin(np.abs(dose - 1)))
        summary["cd_vs_focus_nm"] = [float(v) for v in sweep.cd[:, j1] / NM]
        summary["max_el_percent"] = (
            float(np.nanmax(hi - lo) * 100) if np.isfinite(hi - lo).any() else 0.0
        )
    if not is_grating:
        ew = epe_sweep(im, mask, target, samples, R, focus, dose, S.pattern.sites)
        summary["pw_pass_fraction"] = ew.pass_fraction
    summary["runtime_s"] = time.perf_counter() - t0

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stack = np.stack([im.aerial(mask, float(f)) for f in focus])
        save_h5(
            out / "fields.h5",
            {
                "target": target,
                "mask": mask,
                "aerial": I,
                "latent": V,
                "printed": printed,
                "focus_stack": stack,
                "focus_m": focus,
                "x_m": g.x,
                "y_m": g.y,
            },
            {"pixel_m": g.dx, "dose_nominal": R.dose, "threshold": R.threshold},
        )
        save_csv(out / "metrics.csv", rows)
        if fem_rows:
            save_csv(out / "fem.csv", fem_rows)
            save_csv(out / "process_window.csv", pw_rows)
            save_csv(
                out / "el_dof.csv", [{"el_percent": a * 100, "dof_nm": b / NM} for a, b in frontier]
            )
        save_json(out / "run.json", {"summary": summary, "metadata": run_metadata(cfg)})
        if plots:
            _figures(out, S, mask, I, V, sweep, lat, focus_fine, frontier)
    return summary


def _figures(out, S, mask, I, V, sweep, lat, focus_fine, frontier) -> None:
    import matplotlib.pyplot as plt

    from . import plotting as pl

    g = S.grid
    target = S.target
    half = min(g.width, g.height) / 2
    fig = pl.side_by_side(g, target, mask, I, V, title=S.pattern.name, half=half)
    fig.savefig(out / "summary.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.2, 4.2), constrained_layout=True)
    pl.plot_source(ax, S.shape, S.source)
    fig.savefig(out / "source.png", dpi=130)
    plt.close(fig)

    if S.pattern.sites:
        site = S.pattern.sites[0]
        r = int(round(site.cy / g.dy)) + g.ny // 2
        fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)
        for f in (0.0, 75e-9, 150e-9):
            pl.plot_profile(ax, g.x, S.imager.aerial(mask, f)[r], label=f"focus {f / NM:.0f} nm")
        ax.axhline(S.resist.level, color="k", ls=":", lw=1, label="clearing level")
        ax.plot(g.x / NM, target[r] * 0.05, color="#00a0b0", lw=1, label="target (x0.05)")
        ax.legend(fontsize=7)
        ax.set_title(f"Cut line through '{site.name}'")
        fig.savefig(out / "profile.png", dpi=130)
        plt.close(fig)

    if sweep is not None:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        nd = len(sweep.dose)
        pl.plot_bossung(
            axs[0],
            sweep.focus,
            sweep.dose,
            sweep.cd,
            sweep.target,
            doses_to_show=list(range(0, nd, max(1, nd // 5))),
        )
        err = (sweep.cd - sweep.target) / sweep.target * 100
        pl.plot_fem(
            axs[1],
            sweep.focus,
            sweep.dose,
            err,
            "CD error [%] (black: +-10 %)",
            "%",
            vmin=-30,
            vmax=30,
            pass_map=sweep.in_spec(),
        )
        pl.plot_el_dof(axs[2], frontier)
        fig.savefig(out / "process_window.png", dpi=130)
        plt.close(fig)
