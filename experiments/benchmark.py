"""Uncorrected vs edge-based OPC vs ILT across procedurally generated pattern families.

Stages (all results in ``results/benchmark/``):

1. **Tuning** on the tuning families only (``dense_trenches``, ``iso_trench``;
   seeds disjoint from the test set): ILT filter width x TV weight, OPC
   fragment length. Selection: mean process-window pass fraction, then
   mean nominal EPE RMS. -> ``tuning.csv``
2. **Held-out test** on five unseen families (4 patterns each). Methods:
   ``baseline`` (mask = target), ``opc``, ``ilt_nom`` (nominal condition only),
   ``ilt_eq`` (nominal, capped at the same number of image evaluations as OPC
   used on that pattern) and ``ilt_pw`` (multi-corner). Every final mask is
   judged on a 3x finer grid over 13 foci x 11 doses. -> ``heldout.csv``,
   ``masks.h5``, ``histories.csv``, ``examples/*.png``
3. **Ablations** of ILT (TV, filter, binarisation term, clean-up, source
   sampling) on 10 held-out patterns, with a faster evaluation (optimisation
   grid, 7 x 5 conditions). -> ``ablations.csv``
4. **Statistics**: medians per method and family, paired bootstrap 95 % CIs.
   -> ``summary.json``

Run: ``python experiments/benchmark.py`` (about 30 min on an Apple M1).
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np
from _common import RESULTS, Log, bootstrap_ci, reference_setup

from lithography import patterns as P
from lithography.evaluation import EvalSettings, Evaluator
from lithography.ilt import Corner, ILTConfig, default_corners
from lithography.imaging import Imager
from lithography.io import run_metadata, save_csv, save_h5, save_json
from lithography.model import Setup
from lithography.optimize import comparison_figure, optimize_pattern
from lithography.source import SourceShape, sample

NM = 1e-9
OUT = RESULTS / "benchmark"


def fast_eval_settings() -> EvalSettings:
    return EvalSettings(
        factor=1, focus=np.linspace(-150e-9, 150e-9, 7), dose=np.linspace(0.9, 1.1, 5)
    )


def with_pattern(S: Setup, p: P.Pattern) -> Setup:
    return dataclasses.replace(S, pattern=p)


def flat(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def ilt_cfg(sigma: float, tv: float, corners, **kw) -> ILTConfig:
    return ILTConfig(
        iterations=150, filter_sigma=sigma, tv_weight=tv, bin_weight=0.05, corners=corners, **kw
    )


def main(quick: bool = False) -> None:
    log = Log()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "examples").mkdir(exist_ok=True)
    S0, cfg = reference_setup()
    log(f"dose anchor D0 = {S0.resist.dose:.4f} (clearing level {S0.resist.level:.4f})")
    fast = Evaluator(S0.grid, S0.optics, S0.source, S0.resist, fast_eval_settings())
    full = Evaluator(S0.grid, S0.optics, S0.source, S0.resist, EvalSettings())
    multi = default_corners()
    nominal = [Corner()]

    # ------------------------------------------------------------- 1. tuning
    n_tune = 1 if quick else 3
    tune_pats = P.dataset(n_tune, seed=7, families=P.TUNING_FAMILIES)
    sigmas = [8e-9, 12e-9, 16e-9]
    tvs = [0.002, 0.01]
    frags = [30e-9, 40e-9, 60e-9]
    rows = []
    for p in tune_pats:
        S = with_pattern(S0, p)
        for s in sigmas:
            for tv in tvs:
                r = optimize_pattern(S, fast, ["ilt_pw"], ilt_cfg=ilt_cfg(s, tv, multi))["ilt_pw"]
                rows.append(
                    {
                        **flat(r.metrics),
                        "method": "ilt_pw",
                        "filter_sigma_nm": s / NM,
                        "tv_weight": tv,
                    }
                )
        for fl in frags:
            r = optimize_pattern(S, fast, ["opc"], opc_kw={"fragment_length": fl})["opc"]
            rows.append({**flat(r.metrics), "method": "opc", "fragment_nm": fl / NM})
        log(f"tuning {p.name} done")
    save_csv(OUT / "tuning.csv", rows)

    def best(method, keys):
        cands = {}
        for r in rows:
            if r["method"] == method:
                cands.setdefault(tuple(r[k] for k in keys), []).append(r)
        score = {
            k: (-np.mean([x["pw_pass_fraction"] for x in v]), np.mean([x["epe_rms_nm"] for x in v]))
            for k, v in cands.items()
        }
        return min(score, key=score.get), score

    (b_sigma, b_tv), ilt_scores = best("ilt_pw", ["filter_sigma_nm", "tv_weight"])
    (b_frag,), opc_scores = best("opc", ["fragment_nm"])
    chosen = {"ilt_filter_sigma_nm": b_sigma, "ilt_tv_weight": b_tv, "opc_fragment_nm": b_frag}
    log("chosen hyper-parameters:", chosen)

    # ---------------------------------------------------------- 2. held-out
    n_test = 1 if quick else 4
    test_pats = P.dataset(n_test, seed=0, families=P.HELDOUT_FAMILIES)
    opc_kw = {"fragment_length": b_frag * NM}
    h_rows, hist_rows = [], []
    arrays = {}
    for p in test_pats:
        S = with_pattern(S0, p)
        res = optimize_pattern(S, full, ["baseline", "opc"], opc_kw=opc_kw)
        budget = res["opc"].metrics["evaluations"]
        for name, corners, extra in (
            ("ilt_nom", nominal, {}),
            ("ilt_eq", nominal, {"max_evaluations": budget}),
            ("ilt_pw", multi, {}),
        ):
            r = optimize_pattern(
                S, full, [name], ilt_cfg=ilt_cfg(b_sigma * NM, b_tv, corners, **extra)
            )
            res[name] = r[name]
        for name, r in res.items():
            h_rows.append(flat(r.metrics))
            arrays[f"{p.name}/{name}"] = r.mask
            for h in r.history:
                hist_rows.append({"pattern": p.name, "method": name, **h})
        arrays[f"{p.name}/target"] = S.target
        if p.name.endswith("_0") or p.name.endswith("00"):
            comparison_figure(
                S,
                {k: res[k] for k in ("baseline", "opc", "ilt_pw")},
                OUT / "examples" / f"{p.name}.png",
            )
        log(
            f"held-out {p.name}: "
            + ", ".join(
                f"{k} {v.metrics['epe_rms_nm']:.2f} nm / {v.metrics['pw_pass_fraction']:.0%}"
                for k, v in res.items()
            )
        )
    save_csv(OUT / "heldout.csv", h_rows)
    save_csv(OUT / "histories.csv", hist_rows)
    save_h5(OUT / "masks.h5", arrays, {"pixel_m": S0.grid.dx, "dose_nominal": S0.resist.dose})

    # --------------------------------------------------------- 3. ablations
    abl_pats = [p for i, p in enumerate(test_pats) if i % n_test < (1 if quick else 2)]
    variants = {
        "ilt_pw (chosen)": ({}, None),
        "no TV": ({"tv_weight": 0.0}, None),
        "no filter (pixel ILT)": ({"filter_sigma": 0.0, "kappa_end": 0.0}, None),
        "no binarisation term": ({"bin_weight": 0.0}, None),
        "no MRC clean-up": ({"cleanup": False}, None),
        "nominal corner only": ({"corners": nominal}, None),
        "source step 0.2": ({}, 0.2),
        "source step 0.05": ({}, 0.05),
    }
    a_rows = []
    for p in abl_pats:
        for vname, (over, step) in variants.items():
            S = with_pattern(S0, p)
            if step is not None:
                src = sample(SourceShape("disk", 0.5), step)
                S = dataclasses.replace(S, imager=Imager(S0.grid, S0.optics, src, kernel_tol=3e-2))
            kw = {"corners": multi, **over}
            c = dataclasses.replace(ilt_cfg(b_sigma * NM, b_tv, multi), **kw)
            r = optimize_pattern(S, fast, ["ilt_pw"], ilt_cfg=c)["ilt_pw"]
            a_rows.append({**flat(r.metrics), "variant": vname})
        log(f"ablations {p.name} done")
    save_csv(OUT / "ablations.csv", a_rows)

    # --------------------------------------------------------- 4. statistics
    summary = {
        "chosen": chosen,
        "dose_anchor": S0.resist.dose,
        "tuning_scores": {
            "ilt": {str(k): v for k, v in ilt_scores.items()},
            "opc": {str(k): v for k, v in opc_scores.items()},
        },
    }
    methods = ["baseline", "opc", "ilt_nom", "ilt_eq", "ilt_pw"]
    by = {m: [r for r in h_rows if r["method"] == m] for m in methods}
    base = {r["pattern"]: r for r in by["baseline"]}
    stats = {}
    for m in methods:
        rs = by[m]
        get = lambda k, rs=rs: np.array([r[k] for r in rs], dtype=float)  # noqa: E731
        impr = np.array([1 - r["epe_rms_nm"] / base[r["pattern"]]["epe_rms_nm"] for r in rs])
        stats[m] = {
            "median_epe_rms_nm": float(np.median(get("epe_rms_nm"))),
            "median_epe_p95_nm": float(np.median(get("epe_p95_nm"))),
            "mean_pw_pass_fraction": float(np.mean(get("pw_pass_fraction"))),
            "mean_pw_pass_epe5": float(np.mean(get("pw_pass_epe5"))),
            "mean_pw_pass_epe10": float(np.mean(get("pw_pass_epe10"))),
            "median_dof_nominal_nm": float(np.median(get("dof_nominal_nm"))),
            "median_pvband_nm": float(np.median(get("pvband_nm"))),
            "median_iou": float(np.median(get("iou"))),
            "topology_ok": int(np.sum(get("topology_ok"))),
            "mrc_violations_total": int(np.sum(get("mrc_violations"))),
            "median_vertices": float(np.median(get("vertices"))),
            "median_evaluations": float(np.median(get("evaluations"))),
            "median_runtime_s": float(np.median(get("runtime_s"))),
            "median_epe_improvement": bootstrap_ci(impr),
        }
    pairs = {}
    for a, b in (("ilt_pw", "opc"), ("ilt_nom", "opc"), ("ilt_eq", "opc"), ("ilt_pw", "ilt_nom")):
        A = {r["pattern"]: r for r in by[a]}
        B = {r["pattern"]: r for r in by[b]}
        ks = sorted(A)
        pairs[f"{a} - {b}"] = {
            "pw_pass_fraction": bootstrap_ci(
                [A[k]["pw_pass_fraction"] - B[k]["pw_pass_fraction"] for k in ks], np.mean
            ),
            "epe_rms_nm": bootstrap_ci([A[k]["epe_rms_nm"] - B[k]["epe_rms_nm"] for k in ks]),
            "pvband_nm": bootstrap_ci([A[k]["pvband_nm"] - B[k]["pvband_nm"] for k in ks]),
        }
    fam = {}
    for f in P.HELDOUT_FAMILIES:
        fam[f] = {
            m: {
                "median_epe_rms_nm": float(
                    np.median([r["epe_rms_nm"] for r in by[m] if r["family"] == f])
                ),
                "mean_pw_pass_fraction": float(
                    np.mean([r["pw_pass_fraction"] for r in by[m] if r["family"] == f])
                ),
            }
            for m in methods
        }
    summary.update(
        {
            "methods": stats,
            "paired": pairs,
            "families": fam,
            "n_patterns": len(test_pats),
            "metadata": run_metadata(cfg),
        }
    )
    save_json(OUT / "summary.json", summary)
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one pattern per family (smoke test)")
    main(ap.parse_args().quick)
