"""Figures for the OPC/ILT benchmark (reads results/benchmark/*.csv, summary.json).

Run after ``benchmark.py``:  python experiments/plot_benchmark.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _common import RESULTS

OUT = RESULTS / "benchmark"
METHODS = ["baseline", "opc", "ilt_nom", "ilt_eq", "ilt_pw"]
LABEL = {
    "baseline": "no correction",
    "opc": "edge OPC",
    "ilt_nom": "ILT (nominal)",
    "ilt_eq": "ILT (OPC budget)",
    "ilt_pw": "ILT (focus/dose corners)",
}
COLOR = {
    "baseline": "#9a9a9a",
    "opc": "#2a6fdb",
    "ilt_nom": "#f2a541",
    "ilt_eq": "#c0c0f0",
    "ilt_pw": "#d1495b",
}


def bars(h: pd.DataFrame) -> None:
    fams = list(dict.fromkeys(h["family"]))
    metrics = [
        ("epe_rms_nm", "EPE rms at nominal [nm] (log)", True),
        ("pw_pass_fraction", "process-window pass fraction (CD ±10 %)", False),
        ("pvband_nm", "PV band [nm]", False),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.4), constrained_layout=True)
    w = 0.8 / len(METHODS)
    x = np.arange(len(fams))
    for ax, (k, title, log) in zip(axs, metrics, strict=True):
        for i, m in enumerate(METHODS):
            d = h[h["method"] == m]
            med = [d[d["family"] == f][k].median() for f in fams]
            lo = [d[d["family"] == f][k].min() for f in fams]
            hi = [d[d["family"] == f][k].max() for f in fams]
            xs = x + (i - (len(METHODS) - 1) / 2) * w
            ax.bar(xs, med, w, color=COLOR[m], label=LABEL[m], edgecolor="white", lw=0.5)
            ax.vlines(xs, lo, hi, color="#333", lw=0.8)
        ax.set_xticks(x, fams, rotation=15)
        ax.set_title(title, fontsize=10)
        if log:
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)
    axs[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("Held-out families: median over 4 patterns (bars), min-max (whiskers)")
    fig.savefig(OUT / "benchmark_bars.png", dpi=130)
    plt.close(fig)


def scatter(h: pd.DataFrame) -> None:
    piv = {
        k: h.pivot(index="pattern", columns="method", values=k)
        for k in ("epe_rms_nm", "pw_pass_fraction")
    }
    fam = h.drop_duplicates("pattern").set_index("pattern")["family"]
    fams = list(dict.fromkeys(fam))
    marks = dict(zip(fams, "osD^v<>", strict=False))
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, k, title in (
        (axs[0], "epe_rms_nm", "EPE rms at nominal [nm]"),
        (axs[1], "pw_pass_fraction", "process-window pass fraction"),
    ):
        p = piv[k]
        for f in fams:
            idx = fam.index[fam == f]
            ax.scatter(
                p.loc[idx, "opc"],
                p.loc[idx, "ilt_pw"],
                marker=marks[f],
                s=50,
                label=f,
                edgecolor="k",
                lw=0.5,
            )
        lim = [min(p["opc"].min(), p["ilt_pw"].min()), max(p["opc"].max(), p["ilt_pw"].max())]
        pad = 0.05 * (lim[1] - lim[0] + 1e-9)
        lim = [lim[0] - pad, lim[1] + pad]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"edge OPC: {title}")
        ax.set_ylabel(f"ILT (corners): {title}")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axs[0].text(
        0.03, 0.95, "below diagonal: ILT better", transform=axs[0].transAxes, va="top", fontsize=8
    )
    axs[1].text(
        0.03, 0.95, "above diagonal: ILT better", transform=axs[1].transAxes, va="top", fontsize=8
    )
    axs[1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Per-pattern comparison on the 20 held-out patterns")
    fig.savefig(OUT / "benchmark_scatter.png", dpi=130)
    plt.close(fig)


def ablations(a: pd.DataFrame) -> None:
    order = list(dict.fromkeys(a["variant"]))
    g = a.groupby("variant", sort=False)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
    for ax, (k, title) in zip(
        axs,
        (
            ("epe_rms_nm", "EPE rms [nm]"),
            ("pw_pass_fraction", "PW pass fraction"),
            ("mrc_violations", "MRC violations"),
        ),
        strict=True,
    ):
        med = g[k].mean().reindex(order)
        col = ["#d1495b" if v == order[0] else "#7a8fa6" for v in order]
        ax.barh(order[::-1], med.values[::-1], color=col[::-1])
        for _pat, d in a.groupby("pattern"):
            ax.plot(
                d.set_index("variant")[k].reindex(order).values[::-1],
                order[::-1],
                ".",
                color="k",
                ms=4,
                alpha=0.6,
            )
        ax.set_title(f"{title} (bar: mean, dots: patterns)", fontsize=10)
        ax.grid(axis="x", alpha=0.3)
    for ax in axs[1:]:
        ax.set_yticklabels([])
    fig.suptitle("ILT ablations (fast evaluation grid, 7 foci x 5 doses)")
    fig.savefig(OUT / "ablations.png", dpi=130)
    plt.close(fig)


def convergence(hist: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, m in zip(axs, ("opc", "ilt_pw"), strict=True):
        for _, d in hist[hist["method"] == m].groupby("pattern"):
            y = d["loss"].to_numpy()
            ax.plot(d["evaluations"], y / y[0], color=COLOR[m], alpha=0.35, lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("image evaluations")
        ax.set_ylabel("objective / initial")
        ax.set_title(LABEL[m])
        ax.grid(alpha=0.3)
    fig.savefig(OUT / "convergence_all.png", dpi=130)
    plt.close(fig)


def main() -> None:
    h = pd.read_csv(OUT / "heldout.csv")
    bars(h)
    scatter(h)
    if (OUT / "ablations.csv").exists():
        ablations(pd.read_csv(OUT / "ablations.csv"))
    if (OUT / "histories.csv").exists():
        convergence(pd.read_csv(OUT / "histories.csv"))
    s = json.loads((OUT / "summary.json").read_text())
    for m, v in s["methods"].items():
        print(
            f"{m:9s} EPE {v['median_epe_rms_nm']:6.2f} nm  PW {v['mean_pw_pass_fraction']:.2f}"
            f"  PVB {v['median_pvband_nm']:5.1f}  MRC {v['mrc_violations_total']}"
        )


if __name__ == "__main__":
    main()
