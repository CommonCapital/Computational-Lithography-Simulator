"""Matplotlib figures: masks, aerial images, contours, sources, process windows, convergence."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from optics import Grid  # noqa: E402

from .source import SourcePoints, SourceShape  # noqa: E402

NM = 1e-9
TARGET_STYLE = {"colors": "#00e5ff", "linewidths": 1.0, "linestyles": "--"}
PRINT_STYLE = {"colors": "#39ff14", "linewidths": 1.4}


def _axes_nm(grid: Grid):
    return grid.x / NM, grid.y / NM


def _zoom(ax, grid: Grid, half: float | None):
    if half:
        ax.set_xlim(-half / NM, half / NM)
        ax.set_ylim(-half / NM, half / NM)


def plot_raster(ax, a: np.ndarray, grid: Grid, title: str = "", cmap="gray", half=None, **kw):
    im = ax.imshow(
        a, origin="lower", extent=grid.extent(NM), cmap=cmap, interpolation="nearest", **kw
    )
    ax.set_title(title)
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("y [nm]")
    _zoom(ax, grid, half)
    return im


def overlay_contours(ax, grid: Grid, target=None, latent=None):
    """Target outline (dashed cyan) and printed contour ``latent = 0`` (solid green)."""
    x, y = _axes_nm(grid)
    if target is not None:
        ax.contour(x, y, target, levels=[0.5], **TARGET_STYLE)
    if latent is not None and latent.min() < 0 < latent.max():
        ax.contour(x, y, latent, levels=[0.0], **PRINT_STYLE)


def plot_aerial(ax, I, grid, target=None, latent=None, title="Aerial image", half=None):
    im = plot_raster(ax, I, grid, title, cmap="inferno", half=half, vmin=0)
    overlay_contours(ax, grid, target, latent)
    return im


def side_by_side(grid, target, mask, I, latent, title="", half=None, mask_title="Mask"):
    """Target | mask | aerial image | printed contour overlay."""
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), constrained_layout=True)
    plot_raster(axs[0], target, grid, "Target (cleared)", half=half)
    plot_raster(axs[1], mask, grid, mask_title, half=half)
    overlay_contours(axs[1], grid, target=target)
    im = plot_aerial(axs[2], I, grid, None, latent, "Aerial image + printed", half=half)
    fig.colorbar(im, ax=axs[2], shrink=0.8, label="I / I_clear")
    plot_raster(
        axs[3], (latent >= 0).astype(float), grid, "Printed vs target", half=half, cmap="Greys"
    )
    overlay_contours(axs[3], grid, target, latent)
    if title:
        fig.suptitle(title)
    return fig


def plot_source(ax, shape: SourceShape, pts: SourcePoints, title: str | None = None):
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), "k-", lw=1, label="pupil (sigma = 1)")
    u = np.linspace(-1.1, 1.1, 441)
    inside = shape.contains(*np.meshgrid(u, u))
    if inside.any():
        ax.imshow(
            np.where(inside, 1.0, np.nan),
            extent=[-1.1, 1.1, -1.1, 1.1],
            origin="lower",
            cmap="Oranges",
            vmin=0,
            vmax=3,
            interpolation="nearest",
        )
    s = 18 * pts.w / max(pts.w.max(), 1e-12) * (40 if len(pts) == 1 else 1)
    ax.scatter(
        pts.sx,
        pts.sy,
        s=np.maximum(s, 1),
        c="#e0520b",
        edgecolors="none",
        label=f"{len(pts)} source points",
    )
    ax.set_aspect("equal")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel("sigma_x")
    ax.set_ylabel("sigma_y")
    ax.set_title(title or f"Source: {shape.kind}")
    ax.legend(loc="lower right", fontsize=7)


def plot_profile(ax, x, I, level=None, edges=None, label="aerial", **kw):
    ax.plot(np.asarray(x) / NM, I, label=label, **kw)
    if level is not None:
        ax.axhline(level, color="k", ls=":", lw=1, label=f"clearing level {level:.3f}")
    for e in edges or []:
        ax.axvline(e / NM, color="#00a0b0", ls="--", lw=0.8)
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("I / I_clear")


def plot_bossung(ax, focus, dose, cd, target, tol=0.10, doses_to_show=None):
    """CD versus focus, one curve per dose."""
    idx = range(len(dose)) if doses_to_show is None else doses_to_show
    cmap = plt.get_cmap("viridis")
    for k, j in enumerate(idx):
        ax.plot(
            focus / NM,
            cd[:, j] / NM,
            "-o",
            ms=2.5,
            color=cmap(k / max(1, len(idx) - 1)),
            label=f"dose {dose[j]:.3f}",
        )
    ax.axhspan((1 - tol) * target / NM, (1 + tol) * target / NM, color="g", alpha=0.08)
    ax.axhline(target / NM, color="g", lw=0.8)
    ax.set_xlabel("focus [nm]")
    ax.set_ylabel("CD [nm]")
    ax.set_title("Bossung curves")
    ax.legend(fontsize=6, ncol=2)


def plot_fem(
    ax, focus, dose, values, title, cbar_label, cmap="RdBu_r", vmin=None, vmax=None, pass_map=None
):
    """Focus-exposure heat map (rows = focus, columns = dose)."""
    im = ax.imshow(
        values.T,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[focus[0] / NM, focus[-1] / NM, dose[0], dose[-1]],
    )
    if pass_map is not None and pass_map.any() and not pass_map.all():
        ax.contour(
            focus / NM, dose, pass_map.T.astype(float), levels=[0.5], colors="k", linewidths=1.2
        )
    ax.set_xlabel("focus [nm]")
    ax.set_ylabel("relative dose")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label=cbar_label)
    return im


def plot_el_dof(ax, frontier, label=None):
    """Exposure latitude versus depth of focus."""
    if len(frontier) == 0:
        return
    el = frontier[:, 0] * 100
    dof = frontier[:, 1] / NM
    order = np.argsort(el)
    best = np.maximum.accumulate(dof[order][::-1])[::-1]
    ax.plot(el[order], best, "-", label=label)
    ax.set_xlabel("exposure latitude [%]")
    ax.set_ylabel("depth of focus [nm]")
    ax.set_title("Process window: EL vs DOF")
    ax.grid(alpha=0.3)


def plot_convergence(ax, history, key="loss", x="evaluations", label=None, **kw):
    xs = [h[x] for h in history]
    ys = [h[key] for h in history]
    ax.plot(xs, ys, label=label, **kw)
    ax.set_yscale("log")
    ax.set_xlabel(x.replace("_", " "))
    ax.set_ylabel(key.replace("_", " "))
    ax.grid(alpha=0.3, which="both")


def plot_kernels(fig, kernels, grid: Grid, n=6, half=300e-9):
    """Spatial magnitude of the leading SOCS kernels."""
    from .imaging import ifft2

    n = min(n, kernels.count)
    axs = fig.subplots(1, n)
    for k in range(n):
        h = np.fft.fftshift(ifft2(kernels.H[k]))
        ax = axs[k] if n > 1 else axs
        ax.imshow(np.abs(h), origin="lower", extent=grid.extent(NM), cmap="magma")
        ax.set_xlim(-half / NM, half / NM)
        ax.set_ylim(-half / NM, half / NM)
        ax.set_title(f"k={k}  w={kernels.weights[k]:.3f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    return axs
