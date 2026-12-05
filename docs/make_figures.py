"""Build the README figures in docs/images/ from fresh simulations and stored results.

    python docs/make_figures.py

Produces hero.png, pipeline.png, sources.png, socs_kernels.png, ilt_evolution.gif and
copies of the result figures (DUV/EUV process windows, imaging studies, benchmark) so the
README only links inside docs/. Needs results/ from the CLI runs and experiments.
"""

from __future__ import annotations

import dataclasses
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from _common import reference_setup  # noqa: E402
from PIL import Image  # noqa: E402

from lithography import patterns as P  # noqa: E402
from lithography import plotting as pl  # noqa: E402
from lithography.ilt import ILTConfig, default_corners, run_ilt  # noqa: E402
from lithography.imaging import fft2  # noqa: E402
from lithography.io import load_h5  # noqa: E402
from lithography.source import SourceShape, sample  # noqa: E402

IMG = ROOT / "docs" / "images"
RES = ROOT / "results"
NM = 1e-9
HERO_PATTERN = "random_clip_400"
GREEN, CYAN = "#39ff14", "#00e5ff"


def _ext(g):
    return g.extent(NM)


def _contours(ax, g, T, V):
    x, y = g.x / NM, g.y / NM
    ax.contour(x, y, T, [0.5], colors=CYAN, linewidths=1.0, linestyles="--")
    ax.contour(x, y, V, [0.0], colors=GREEN, linewidths=1.4)


def hero(S0) -> None:
    pats = {p.name: p for p in P.dataset(4, seed=0, families=P.HELDOUT_FAMILIES)}
    masks = load_h5(RES / "benchmark" / "masks.h5")
    p = pats[HERO_PATTERN]
    S = dataclasses.replace(S0, pattern=p)
    g, T = S.grid, S.target
    panels = [
        ("Target layout", T, None),
        ("No correction", T, T),
        ("Edge-based OPC", masks[f"{p.name}/opc"], T),
        ("Inverse lithography", masks[f"{p.name}/ilt_pw"], T),
    ]
    plt.style.use("dark_background")
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    for ax, (title, M, tgt) in zip(axs, panels, strict=True):
        if tgt is None:
            ax.imshow(T, origin="lower", extent=_ext(g), cmap="gray", interpolation="nearest")
        else:
            I = S.imager.aerial(M)
            V = S.resist.latent(I, g)
            ax.imshow(I, origin="lower", extent=_ext(g), cmap="inferno", vmin=0)
            ax.imshow(
                np.ma.masked_where(M < 0.5, M),
                origin="lower",
                extent=_ext(g),
                cmap="Blues",
                alpha=0.28,
                vmin=0,
                vmax=1.4,
                interpolation="nearest",
            )
            _contours(ax, g, T, V)
        ax.set_title(title, fontsize=14, color="white")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-560, 560)
        ax.set_ylim(-560, 560)
    fig.suptitle(
        "193 nm · NA 0.85 · disk σ 0.5   —   aerial image, mask (blue), printed "
        "contour (green), target (cyan)",
        fontsize=12,
        color="#cccccc",
    )
    fig.savefig(IMG / "hero.png", dpi=110, facecolor="black")
    plt.close(fig)
    plt.style.use("default")


def pipeline(S0) -> None:
    p = P.make("elbows", 1)
    S = dataclasses.replace(S0, pattern=p)
    g, T = S.grid, S.target

    npad = 4 * g.nx  # zero-padded for a smooth display of the spectrum
    spec = np.fft.fftshift(np.abs(fft2(np.pad(T, ((0, npad - g.ny), (0, npad - g.nx))))))
    I = S.imager.aerial(T)
    V = S.resist.latent(I, g)
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.3), constrained_layout=True)
    pl.plot_raster(axs[0], T, g, "1. Mask  M(x, y)", half=0.6e-6)
    fc = S.optics.NA / S.optics.wavelength
    f = np.fft.fftshift(np.fft.fftfreq(npad, g.dx)) * 1e-6
    axs[1].imshow(
        np.log10(spec + 1e-3), origin="lower", cmap="magma", extent=[f[0], f[-1], f[0], f[-1]]
    )
    t = np.linspace(0, 2 * np.pi, 200)
    for s, (sx, sy) in enumerate([(0, 0), (0.5, 0), (-0.5, 0)]):
        axs[1].plot(
            (fc * np.cos(t) - sx * fc) * 1e-6,
            (fc * np.sin(t) - sy * fc) * 1e-6,
            color="cyan",
            lw=1.2 if s == 0 else 0.8,
            ls="-" if s == 0 else ":",
        )
    axs[1].set_xlim(-3 * fc * 1e-6, 3 * fc * 1e-6)
    axs[1].set_ylim(-3 * fc * 1e-6, 3 * fc * 1e-6)
    axs[1].set_title("2. Spectrum |FM| and shifted pupils P(f+s)")
    axs[1].set_xlabel("f_x [1/um]")
    axs[1].set_ylabel("f_y [1/um]")
    pl.plot_aerial(axs[2], I, g, None, None, "3. Aerial image  I = Σ w_s |A_s|²", half=0.6e-6)
    pl.plot_raster(
        axs[3],
        (V >= 0).astype(float),
        g,
        "4. Resist: cleared where D·I ≥ Eth",
        half=0.6e-6,
        cmap="Greys",
    )
    pl.overlay_contours(axs[3], g, T, V)
    fig.savefig(IMG / "pipeline.png", dpi=110)
    plt.close(fig)


def sources() -> None:
    shapes = [
        SourceShape("coherent", 0.0),
        SourceShape("disk", 0.5),
        SourceShape("annulus", 0.9, sigma_in=0.6),
        SourceShape("dipole", pole_center=0.7, pole_radius=0.2),
        SourceShape("quadrupole", pole_center=0.65, pole_radius=0.2),
        SourceShape("quasar", 0.9, sigma_in=0.6, opening_deg=30),
    ]
    fig, axs = plt.subplots(1, 6, figsize=(18, 3.3), constrained_layout=True)
    for ax, sh in zip(axs, shapes, strict=True):
        pts = sample(sh, 0.05)
        pl.plot_source(ax, sh, pts, f"{sh.kind}  ({len(pts)} points)")
        ax.get_legend().remove() if ax.get_legend() else None
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.savefig(IMG / "sources.png", dpi=110)
    plt.close(fig)


def kernels(S0) -> None:
    fig = plt.figure(figsize=(15, 2.9), constrained_layout=True)
    pl.plot_kernels(fig, S0.imager.kernels(0.0), S0.grid, n=6, half=300e-9)
    fig.suptitle(
        f"Leading SOCS kernels |h_k(x)| (disk σ 0.5, {S0.imager.kernels(0.0).count} kernels kept)"
    )
    fig.savefig(IMG / "socs_kernels.png", dpi=110)
    plt.close(fig)


def ilt_gif(S0) -> None:
    p = {q.name: q for q in P.dataset(4, seed=0, families=P.HELDOUT_FAMILIES)}[HERO_PATTERN]
    S = dataclasses.replace(S0, pattern=p)
    g, T = S.grid, S.target
    snaps = []

    def cb(h, m):
        if h["iter"] % 5 == 0 or h["iter"] == 149:
            snaps.append((h["iter"], h["loss"], m.copy()))

    cfg = ILTConfig(iterations=150, filter_sigma=16e-9, tv_weight=0.002, corners=default_corners())
    run_ilt(S.imager, T, S.resist, cfg, callback=cb)
    frames = []
    for it, loss, m in snaps:
        I = S.imager.aerial(m)
        V = S.resist.latent(I, g)
        fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.2), constrained_layout=True)
        axs[0].imshow(m, origin="lower", extent=_ext(g), cmap="gray", vmin=0, vmax=1)
        axs[0].contour(g.x / NM, g.y / NM, T, [0.5], colors=CYAN, linewidths=1, linestyles="--")
        axs[0].set_title(f"mask, iteration {it}")
        axs[1].imshow(I, origin="lower", extent=_ext(g), cmap="inferno", vmin=0, vmax=0.9)
        _contours(axs[1], g, T, V)
        axs[1].set_title(f"aerial + printed  (loss {loss:.4f})")
        for a in axs:
            a.set_xlim(-560, 560)
            a.set_ylim(-560, 560)
            a.set_xticks([])
            a.set_yticks([])
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(
        IMG / "ilt_evolution.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[150] * (len(frames) - 1) + [1500],
        loop=0,
    )


COPIES = {
    "duv/summary.png": "duv_summary.png",
    "duv/process_window.png": "duv_process_window.png",
    "duv/profile.png": "duv_profile.png",
    "euv/process_window.png": "euv_process_window.png",
    "euv/summary.png": "euv_summary.png",
    "imaging/coherence.png": "coherence.png",
    "imaging/rayleigh.png": "rayleigh.png",
    "imaging/source_sampling.png": "source_sampling.png",
    "imaging/socs.png": "socs_speed.png",
    "imaging/focus_profiles.png": "focus_profiles.png",
    "benchmark/benchmark_bars.png": "benchmark_bars.png",
    "benchmark/benchmark_scatter.png": "benchmark_scatter.png",
    "benchmark/ablations.png": "ablations.png",
    "benchmark/convergence_all.png": "convergence_all.png",
}


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    S0, _ = reference_setup()
    for f in (hero, pipeline, kernels, ilt_gif):
        f(S0)
        print("made", f.__name__)
    sources()
    for src, dst in COPIES.items():
        if (RES / src).exists():
            shutil.copy(RES / src, IMG / dst)
    for f in sorted((RES / "benchmark" / "examples").glob("*.png")):
        shutil.copy(f, IMG / f"example_{f.name}")
    print("figures in", IMG)


if __name__ == "__main__":
    main()
