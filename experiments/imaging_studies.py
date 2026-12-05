"""Forward-imaging studies on the manual's 100 nm line/space benchmark.

1. Partial coherence: sigma = 0 ... 0.9 -> image contrast, NILS, max exposure
   latitude, DOF at 8 % EL.                       -> coherence.csv / .png
2. Resolution scaling: smallest printable half-pitch versus lambda/NA for
   193/248/365 nm and several NA, coherent and sigma = 0.5. -> rayleigh.csv / .png
3. Source sampling: error versus the continuous-disk closed form, and the
   change of the L/S image under refinement.    -> source_sampling.csv / .png
4. Abbe vs SOCS: kernel count, truncation error and runtime. -> socs.csv / .png
5. Focus behaviour: aerial-image cut lines through focus. -> focus_profiles.png

Run: ``python experiments/imaging_studies.py`` (about 3 minutes).
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from _common import RESULTS, Log
from optics import Grid

from lithography import analytic as A
from lithography import patterns as P
from lithography.imaging import Imager
from lithography.io import save_csv
from lithography.metrics import measure_cd
from lithography.process_window import dose_latitude, el_dof, level_to_size
from lithography.pupil import Optics
from lithography.resist import ResistModel
from lithography.source import SourceShape, sample

NM = 1e-9
OUT = RESULTS / "imaging"
LS = Grid(240, 256, 5e-9, 5e-9)


def ls_setup(sigma: float, step: float = 0.1, optics: Optics | None = None):
    p = P.line_space(100, 200, LS)
    shape = SourceShape("coherent") if sigma == 0 else SourceShape("disk", sigma)
    im = Imager(LS, optics or Optics(), sample(shape, step))
    return p, im


def coherence(log) -> None:
    rows = []
    focus = np.linspace(-250, 250, 51) * NM
    for sigma in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        p, im = ls_setup(sigma)
        T = p.target(LS)
        I = im.aerial(T)
        row = {
            "sigma": sigma,
            "I_max": I.max(),
            "I_min": I.min(),
            "contrast": (I.max() - I.min()) / (I.max() + I.min()),
        }
        if row["contrast"] > 1e-6:
            site = p.sites[0]
            level = level_to_size(I, LS, site)
            R = ResistModel(0.5, 0.5 / level)
            row["clearing_level"] = level
            row["nils"] = measure_cd(I - level, LS, site, I)["nils"]
            lo, hi = dose_latitude(im, T, site, R, focus, 0.10)
            dof, _ = el_dof(focus, lo, hi, np.array([0.05, 0.08]))
            row["max_el_percent"] = float(np.nanmax(hi - lo) * 100)
            row["dof_el5_nm"] = dof[0] / NM
            row["dof_el8_nm"] = dof[1] / NM
        rows.append(row)
        log(f"sigma {sigma}: contrast {row['contrast']:.3f}")
    save_csv(OUT / "coherence.csv", rows)
    s = [r["sigma"] for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    axs[0].plot(s, [r["contrast"] for r in rows], "o-")
    axs[0].axvline(0.136, color="gray", ls=":", label=r"$\sigma$ where $\pm1$ orders enter")
    axs[0].set_xlabel(r"partial coherence $\sigma$")
    axs[0].set_ylabel("image contrast")
    axs[0].legend(fontsize=8)
    axs[0].set_title("100 nm L/S (k1 = 0.44)")
    ok = [r for r in rows if "nils" in r]
    axs[1].plot([r["sigma"] for r in ok], [r["nils"] for r in ok], "o-", color="C1")
    axs[1].set_xlabel(r"$\sigma$")
    axs[1].set_ylabel("NILS at best focus")
    axs[2].plot([r["sigma"] for r in ok], [r["dof_el5_nm"] for r in ok], "o-", label="EL 5 %")
    axs[2].plot([r["sigma"] for r in ok], [r["dof_el8_nm"] for r in ok], "s-", label="EL 8 %")
    axs[2].set_xlabel(r"$\sigma$")
    axs[2].set_ylabel("DOF [nm]")
    axs[2].legend()
    for a in axs:
        a.grid(alpha=0.3)
    fig.savefig(OUT / "coherence.png", dpi=140)
    plt.close(fig)


def rayleigh(log) -> None:
    """Smallest half-pitch whose 1:1 grating prints with NILS >= 1 (sigma 0.5) / any modulation."""
    rows = []
    for wl in (365e-9, 248e-9, 193e-9):
        for na in (0.5, 0.6, 0.7, 0.8, 0.9):
            o = Optics(wavelength=wl, NA=na)
            src = sample(SourceShape("disk", 0.5), 0.1)
            hp_ok = None
            for hp in np.arange(0.20, 0.80, 0.01) * wl / na:
                pitch = 2 * hp
                n = 64
                g = Grid(n, 8, 4 * pitch / n, 4 * pitch / n)
                X, _ = g.mesh()
                M = (np.cos(2 * np.pi * X / pitch) >= 0).astype(float)  # 1:1 binary grating
                I = Imager(g, o, src, kernel_tol=0).aerial(M)
                if np.ptp(I) < 1e-9:
                    continue
                site = A_site(pitch)
                lv = 0.5 * (I.max() + I.min())
                nils = measure_cd(I - lv, g, site, I)["nils"]
                if nils >= 1.0:
                    hp_ok = hp
                    break
            rows.append(
                {
                    "wavelength_nm": wl / NM,
                    "NA": na,
                    "lambda_over_NA_nm": wl / na / NM,
                    "min_half_pitch_nm": hp_ok / NM,
                    "k1": hp_ok * na / wl,
                }
            )
        log(f"lambda {wl / NM:.0f} nm done")
    save_csv(OUT / "rayleigh.csv", rows)
    fig, ax = plt.subplots(figsize=(5.2, 4), constrained_layout=True)
    for wl, mk in ((365, "o"), (248, "s"), (193, "^")):
        sub = [r for r in rows if r["wavelength_nm"] == wl]
        ax.plot(
            [r["lambda_over_NA_nm"] for r in sub],
            [r["min_half_pitch_nm"] for r in sub],
            mk,
            label=f"{wl} nm",
        )
    x = np.array([150, 800])
    k1 = np.mean([r["k1"] for r in rows])
    ax.plot(x, k1 * x, "k--", lw=1, label=f"fit: half-pitch = {k1:.2f} lambda/NA")
    ax.set_xlabel(r"$\lambda$/NA [nm]")
    ax.set_ylabel("smallest half-pitch with NILS >= 1 [nm]")
    ax.set_title(r"Rayleigh scaling (disk $\sigma$ = 0.5)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(OUT / "rayleigh.png", dpi=140)
    plt.close(fig)


def A_site(pitch):
    from lithography.metrics import CDSite

    return CDSite("ls", 0.0, 0.0, "x", pitch / 2)


def source_sampling(log) -> None:
    g = Grid.square(256, 5e-9)
    X, _ = g.mesh()
    p = g.width / 7
    M = 0.5 + 0.4 * np.cos(2 * np.pi * X / p)
    ref = A.sinusoid_disk_source(X, 0.5, 0.4, p, Optics(), 0.5)
    lsp, _ = ls_setup(0.5)
    T = lsp.target(LS)
    prev = None
    rows = []
    for step in (0.4, 0.2, 0.1, 0.05, 0.025, 0.0125):
        src = sample(SourceShape("disk", 0.5), step)
        t0 = time.perf_counter()
        I = Imager(g, Optics(), src, pixel_correction=False, kernel_tol=0).aerial(M)
        t = time.perf_counter() - t0
        I_ls = Imager(LS, Optics(), src, kernel_tol=0).aerial(T)
        rows.append(
            {
                "step": step,
                "points": len(src),
                "seconds": t,
                "sinusoid_max_rel_err": float(np.abs(I - ref).max() / ref.max()),
                "ls_change_vs_previous": np.nan
                if prev is None
                else float(np.abs(I_ls - prev).max()),
            }
        )
        prev = I_ls
        log(f"source step {step}: {len(src)} points")
    save_csv(OUT / "source_sampling.csv", rows)
    fig, ax = plt.subplots(figsize=(5.4, 4), constrained_layout=True)
    n = [r["points"] for r in rows]
    ax.loglog(
        n,
        [r["sinusoid_max_rel_err"] for r in rows],
        "o-",
        label="sinusoid: error vs continuous-source closed form",
    )
    ax.loglog(
        n[1:],
        [r["ls_change_vs_previous"] for r in rows[1:]],
        "s-",
        label="100 nm L/S: change on refinement",
    )
    ax.axhline(0.02, color="r", ls=":", label="manual limit 2 %")
    ax.set_xlabel("source points")
    ax.set_ylabel("max |dI| (relative)")
    ax.set_title(r"Source sampling, disk $\sigma$ = 0.5")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")
    fig.savefig(OUT / "source_sampling.png", dpi=140)
    plt.close(fig)


def socs(log) -> None:
    g = Grid.square(256, 5e-9)
    M = P.make("random_clip", 0).target(g)
    src = sample(SourceShape("disk", 0.5), 0.1)
    full = Imager(g, Optics(), src, kernel_tol=0)
    t0 = time.perf_counter()
    ref = full.abbe(M)
    t_abbe = time.perf_counter() - t0
    rows = []
    for tol in (0.3, 0.1, 0.05, 0.03, 0.01, 3e-3, 1e-3, 0.0):
        im = Imager(g, Optics(), src, kernel_tol=tol)
        t0 = time.perf_counter()
        k = im.kernels(0.0)
        t_k = time.perf_counter() - t0
        im.aerial(M)
        t0 = time.perf_counter()
        for _ in range(5):
            I = im.aerial(M)
        t_i = (time.perf_counter() - t0) / 5
        rows.append(
            {
                "kernel_tol": tol,
                "kernels": k.count,
                "discarded": k.discarded,
                "max_abs_err": float(np.abs(I - ref).max()),
                "image_seconds": t_i,
                "kernel_seconds": t_k,
                "abbe_seconds": t_abbe,
                "source_points": len(src),
            }
        )
    log("SOCS sweep done")
    save_csv(OUT / "socs.csv", rows)
    fig, ax = plt.subplots(figsize=(5.4, 4), constrained_layout=True)
    K = [r["kernels"] for r in rows]
    ax.semilogy(K, [max(r["max_abs_err"], 1e-16) for r in rows], "o-", label="max |I - I_Abbe|")
    ax2 = ax.twinx()
    ax2.plot(K, [r["image_seconds"] * 1e3 for r in rows], "s--", color="C1", label="SOCS time")
    ax2.axhline(t_abbe * 1e3, color="C1", ls=":", label=f"Abbe time ({len(src)} points)")
    ax.set_xlabel("SOCS kernels K")
    ax.set_ylabel("max abs. error (clear field = 1)")
    ax2.set_ylabel("time per image [ms]")
    ax.set_title("Hopkins/SOCS vs Abbe, 256 x 256")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="center right")
    ax.grid(alpha=0.3)
    fig.savefig(OUT / "socs.png", dpi=140)
    plt.close(fig)


def focus_profiles(log) -> None:
    p, im = ls_setup(0.5)
    T = p.target(LS)
    fig, ax = plt.subplots(figsize=(6.4, 3.8), constrained_layout=True)
    cmap = plt.get_cmap("plasma")
    for k, f in enumerate((0, 50, 100, 150, 200, 250)):
        I = im.aerial(T, f * NM)
        ax.plot(LS.x / NM, I[128], color=cmap(k / 6), label=f"{f} nm")
    level = level_to_size(im.aerial(T), LS, p.sites[0])
    ax.axhline(level, color="k", ls=":", label="dose-to-size level")
    ax.set_xlim(-300, 300)
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("I / I_clear")
    ax.set_title("100 nm L/S through focus")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(OUT / "focus_profiles.png", dpi=140)
    plt.close(fig)
    log("focus profiles done")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    log = Log()
    coherence(log)
    rayleigh(log)
    source_sampling(log)
    socs(log)
    focus_profiles(log)
