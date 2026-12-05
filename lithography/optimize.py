"""Mask optimisation pipeline: uncorrected baseline, edge-based OPC and ILT on one pattern.

``python -m lithography optimize --config configs/ilt.yaml`` runs
:func:`run_optimization`. Every method is judged by the same
:class:`lithography.evaluation.Evaluator` (finer grid, denser focus-dose
sweep, hard resist). Outputs:

* ``masks.h5`` - target, every final mask, the ILT continuous mask and the
  nominal aerial images (optimisation grid);
* ``metrics.csv`` - one row per method;
* ``history_<method>.csv`` - convergence;
* ``run.json`` - configuration, summary and provenance;
* ``comparison.png``, ``convergence.png``, ``process_window.png``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .evaluation import EvalSettings, Evaluator
from .geometry import resample_nearest
from .ilt import Corner, ILTConfig, default_corners, run_ilt
from .io import run_metadata, save_csv, save_h5, save_json
from .model import Setup, build
from .opc import fragment_mask, run_opc

NM = 1e-9
METHODS = ("baseline", "opc", "ilt")


def ilt_config(c: dict | None, mrc_cfg: dict | None = None) -> ILTConfig:
    """:class:`ILTConfig` from a config mapping (see ``configs/ilt.yaml``)."""
    c = dict(c or {})
    m = mrc_cfg or {}
    corners_cfg = c.pop("corners", "nominal")
    if corners_cfg in (None, "nominal"):
        corners = [Corner()]
    elif isinstance(corners_cfg, dict):
        corners = default_corners(
            float(corners_cfg.get("focus", 50e-9)), float(corners_cfg.get("dose", 0.05))
        )
    else:
        corners = [Corner(float(a), float(b), float(w)) for a, b, w in corners_cfg]
    beta = c.pop("beta", [20.0, 80.0])
    kappa = c.pop("kappa", [4.0, 32.0])
    return ILTConfig(
        iterations=int(c.get("iterations", 150)),
        lr=float(c.get("lr", 0.05)),
        beta_start=float(beta[0]),
        beta_end=float(beta[1]),
        kappa_start=float(kappa[0]),
        kappa_end=float(kappa[1]),
        tv_weight=float(c.get("tv_weight", 0.002)),
        bin_weight=float(c.get("bin_weight", 0.05)),
        filter_sigma=float(c.get("filter_sigma", 12e-9)),
        corners=corners,
        min_width=float(m.get("min_width", 40e-9)),
        min_space=float(m.get("min_space", 40e-9)),
        cleanup=bool(c.get("cleanup", True)),
        max_evaluations=c.get("max_evaluations"),
    )


def opc_kwargs(c: dict | None, mrc_cfg: dict | None = None) -> dict:
    c = dict(c or {})
    m = mrc_cfg or {}
    return {
        "fragment_length": float(c.get("fragment_length", 40e-9)),
        "iterations": int(c.get("iterations", 25)),
        "damping": float(c.get("damping", 0.7)),
        "max_bias": float(c.get("max_bias", 40e-9)),
        "min_width": float(m.get("min_width", 40e-9)),
        "min_space": float(m.get("min_space", 40e-9)),
        "max_evaluations": c.get("max_evaluations"),
    }


def eval_settings(c: dict | None, mrc_cfg: dict | None = None) -> EvalSettings:
    c = dict(c or {})
    m = mrc_cfg or {}
    f0, f1, nf = c.get("focus_nm", [-150, 150, 13])
    d0, d1, nd = c.get("dose", [0.9, 1.1, 11])
    return EvalSettings(
        factor=int(c.get("factor", 3)),
        focus=np.linspace(f0, f1, int(nf)) * NM,
        dose=np.linspace(d0, d1, int(nd)),
        cd_tol=float(c.get("cd_tol", 0.10)),
        min_width=float(m.get("min_width", 40e-9)),
        min_space=float(m.get("min_space", 40e-9)),
    )


@dataclass
class MethodResult:
    name: str
    mask: np.ndarray  # optimisation grid
    mask_fine: np.ndarray  # evaluation grid
    metrics: dict
    history: list[dict] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def optimize_pattern(
    S: Setup,
    evaluator: Evaluator,
    methods=METHODS,
    opc_kw: dict | None = None,
    ilt_cfg: ILTConfig | None = None,
    sweep: bool = True,
    progress=None,
) -> dict[str, MethodResult]:
    """Run the requested methods on ``S.pattern`` and evaluate every final mask."""
    g, im, R = S.grid, S.imager, S.resist
    fg = evaluator.grid
    T = S.pattern.target(g)
    Tf = S.pattern.target(fg)
    out: dict[str, MethodResult] = {}
    for name in methods:
        if progress:
            progress(name)
        t0 = time.perf_counter()
        if name == "baseline":
            res = MethodResult(name, T, Tf, {})
            evals, hist, extra = 0, [], {}
        elif name == "opc":
            r = run_opc(im, T, R, **(opc_kw or {}))
            bias = np.round(r.bias / NM) * NM  # 1 nm mask-writer grid
            M = fragment_mask(T, g, r.fragments, bias)
            Mf = fragment_mask(Tf, fg, r.fragments, bias)
            res = MethodResult(name, M, Mf, {})
            evals, hist = r.evaluations, r.history
            extra = {"fragments": len(r.fragments), "bias_nm": bias / NM}
        elif name.startswith("ilt"):
            r = run_ilt(im, T, R, ilt_cfg or ILTConfig())
            Mf = resample_nearest(r.mask_binary, evaluator.settings.factor)
            res = MethodResult(name, r.mask_binary, Mf, {})
            evals, hist = r.evaluations, r.history
            extra = {
                "mask_continuous": r.mask_continuous,
                "mrc_before_cleanup": r.mrc_before_cleanup["violations"],
            }
        else:
            raise ValueError(f"unknown method {name!r}")
        runtime = time.perf_counter() - t0
        res.metrics = evaluator.evaluate(res.mask_fine, Tf, S.pattern.sites, sweep=sweep)
        res.metrics.update(
            {
                "method": name,
                "pattern": S.pattern.name,
                "family": S.pattern.family,
                "split": S.pattern.split,
                "evaluations": evals,
                "runtime_s": runtime,
            }
        )
        if "mrc_before_cleanup" in extra:
            res.metrics["mrc_before_cleanup"] = extra["mrc_before_cleanup"]
        res.history, res.extra = hist, extra
        out[name] = res
    return out


def run_optimization(cfg: dict, out_dir: str | Path | None = None, plots: bool = True) -> dict:
    """Optimise the configured pattern with the configured methods."""
    t0 = time.perf_counter()
    S = build(cfg)
    mrc_cfg = cfg.get("mrc", {})
    methods = cfg.get("methods", list(METHODS))
    ev = Evaluator(
        S.grid, S.optics, S.source, S.resist, eval_settings(cfg.get("evaluation"), mrc_cfg)
    )
    res = optimize_pattern(
        S, ev, methods, opc_kwargs(cfg.get("opc"), mrc_cfg), ilt_config(cfg.get("ilt"), mrc_cfg)
    )
    rows = [r.metrics for r in res.values()]
    summary = {
        "pattern": S.pattern.name,
        "dose_nominal": S.resist.dose,
        "methods": {
            r.name: {k: v for k, v in r.metrics.items() if not k.startswith("_")}
            for r in res.values()
        },
        "runtime_s": time.perf_counter() - t0,
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arrays = {"target": S.target}
        for r in res.values():
            arrays[f"mask_{r.name}"] = r.mask
            arrays[f"aerial_{r.name}"] = S.imager.aerial(r.mask)
            if "mask_continuous" in r.extra:
                arrays[f"mask_{r.name}_continuous"] = r.extra["mask_continuous"]
        save_h5(out / "masks.h5", arrays, {"pixel_m": S.grid.dx, "dose_nominal": S.resist.dose})
        save_csv(out / "metrics.csv", rows)
        for r in res.values():
            if r.history:
                save_csv(out / f"history_{r.name}.csv", r.history)
        save_json(out / "run.json", {"summary": summary, "metadata": run_metadata(cfg)})
        if plots:
            comparison_figure(S, res, out / "comparison.png")
            convergence_figure(res, out / "convergence.png")
            pw_figure(res, out / "process_window.png")
    return summary


# ------------------------------------------------------------------ figures
def comparison_figure(S: Setup, res: dict[str, MethodResult], path, half=None):
    import matplotlib.pyplot as plt

    from . import plotting as pl

    g = S.grid
    T = S.target
    half = half or 0.45e-6
    n = len(res)
    fig, axs = plt.subplots(n, 3, figsize=(11, 3.4 * n), constrained_layout=True, squeeze=False)
    for i, r in enumerate(res.values()):
        I = S.imager.aerial(r.mask)
        V = S.resist.latent(I, g)
        pl.plot_raster(axs[i, 0], r.mask, g, f"{r.name}: mask", half=half)
        pl.overlay_contours(axs[i, 0], g, target=T)
        pl.plot_aerial(axs[i, 1], I, g, T, V, f"{r.name}: aerial + contour", half=half)
        m = r.metrics
        sw = m.get("_sweep")
        if sw is not None:
            pl.plot_fem(
                axs[i, 2],
                sw.focus,
                sw.dose,
                sw.epe_max / NM,
                f"max |EPE| [nm]  (CD pass {m['pw_pass_fraction']:.0%})",
                "nm",
                cmap="viridis",
                vmin=0,
                vmax=20,
                pass_map=sw.passed,
            )
        axs[i, 0].set_title(f"{r.name}: mask  (EPE rms {m['epe_rms_nm']:.2f} nm)")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def convergence_figure(res: dict[str, MethodResult], path):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    for r in res.values():
        if not r.history:
            continue
        if r.name == "opc":
            axs[0].plot(
                [h["evaluations"] for h in r.history],
                [h["epe_rms_nm"] for h in r.history],
                "-o",
                ms=3,
                label="OPC",
            )
        else:
            axs[1].plot(
                [h["evaluations"] for h in r.history],
                [h["loss"] for h in r.history],
                label=r.name.upper(),
            )
    axs[0].set_xlabel("image evaluations")
    axs[0].set_ylabel("EPE rms at nominal [nm]")
    axs[0].set_title("Edge-based OPC")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("image evaluations (forward + adjoint)")
    axs[1].set_ylabel("objective")
    axs[1].set_title("ILT")
    for a in axs:
        a.grid(alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pw_figure(res: dict[str, MethodResult], path):
    import matplotlib.pyplot as plt

    from . import plotting as pl

    n = len(res)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 3.6), constrained_layout=True, squeeze=False)
    for i, r in enumerate(res.values()):
        sw = r.metrics.get("_sweep")
        if sw is None:
            continue
        pl.plot_fem(
            axs[0, i],
            sw.focus,
            sw.dose,
            sw.epe_max / NM,
            f"{r.name}: max |EPE| [nm]",
            "nm",
            cmap="viridis",
            vmin=0,
            vmax=20,
            pass_map=sw.passed,
        )
    fig.savefig(path, dpi=120)
    plt.close(fig)
