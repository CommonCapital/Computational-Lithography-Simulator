"""Validation suite: every check compares against a closed form or an exact identity.

Run with ``python -m lithography validate``; the front end and the tests use
the same functions. Each check returns ``(measured, tolerance, detail)``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from optics import Grid
from optics.propagation import angular_spectrum_transfer

from . import analytic as A
from . import patterns as P
from .geometry import Rect, fine_grid, rasterize, resample_nearest
from .ilt import ILTConfig, default_corners, design_map, loss_and_grad
from .imaging import Imager, fft2, ifft2
from .metrics import CDSite, edge_samples, epe, measure_cd
from .pupil import Optics, pupil
from .resist import ResistModel
from .source import SourceShape, sample

OPT = Optics()
G256 = Grid.square(256, 5e-9)


def _ls_grid() -> Grid:
    return Grid(240, 256, 5e-9, 5e-9)


def _test_mask(grid: Grid) -> np.ndarray:
    rects = [
        Rect.centered(2.5e-9, 2.5e-9, 100e-9, 400e-9),
        Rect.centered(202.5e-9, 52.5e-9, 100e-9, 100e-9),
        Rect.centered(-197.5e-9, -147.5e-9, 200e-9, 100e-9),
    ]
    return rasterize(rects, grid)


# ------------------------------------------------------------------ checks
def check_clear_field():
    worst = 0.0
    for shape in (
        SourceShape("disk", 0.5),
        SourceShape("annulus", 0.9, sigma_in=0.6),
        SourceShape("quasar", 0.9, sigma_in=0.6),
    ):
        im = Imager(G256, Optics(zernike={7: 0.05, 9: 0.03}), sample(shape, 0.1), kernel_tol=0)
        for f in (0.0, 120e-9):
            worst = max(worst, np.abs(im.aerial(np.ones(G256.shape), f) - 1).max())
    return worst, 1e-12, "max |I - 1| for a clear mask (3 sources, 2 foci, aberrations)"


def check_coherent_sinusoid():
    X, _ = G256.mesh()
    p = G256.width / 4
    M = 0.5 + 0.4 * np.cos(2 * np.pi * X / p)
    im = Imager(G256, OPT, sample(SourceShape("coherent")), pixel_correction=False)
    err = max(
        np.abs(im.aerial(M, f) - A.sinusoid_coherent(X, 0.5, 0.4, p, OPT, f)).max()
        for f in (0.0, 80e-9, -150e-9)
    )
    return err, 1e-12, "coherent three-beam image incl. defocus vs closed form"


def check_coherent_cutoff():
    X, _ = G256.mesh()
    p = G256.width / 7  # 1/p = 5.47/um > NA/lambda = 4.40/um
    M = 0.5 + 0.4 * np.cos(2 * np.pi * X / p)
    I = Imager(G256, OPT, sample(SourceShape("coherent"))).aerial(M)
    return float(np.ptp(I)), 1e-12, "coherent image of a grating beyond NA/lambda is flat"


def check_partial_coherence():
    X, _ = G256.mesh()
    p = G256.width / 7
    M = 0.5 + 0.4 * np.cos(2 * np.pi * X / p)
    I = Imager(G256, OPT, sample(SourceShape("disk", 0.5), 0.1), pixel_correction=False).aerial(M)
    ref = A.sinusoid_disk_source(X, 0.5, 0.4, p, OPT, 0.5)
    return (
        float(np.abs(I - ref).max() / ref.max()),
        0.02,
        ("sampled disk source (step 0.1) vs continuous-source closed form"),
    )


def check_source_refinement():
    g = _ls_grid()
    M = P.line_space(100, 200, g).target(g)
    Ia = Imager(g, OPT, sample(SourceShape("disk", 0.5), 0.1)).aerial(M)
    Ib = Imager(g, OPT, sample(SourceShape("disk", 0.5), 0.05)).aerial(M)
    return float(np.abs(Ia - Ib).max()), 0.02, "|I(step 0.1) - I(step 0.05)|, 100 nm L/S"


def check_binary_grating():
    g = _ls_grid()
    M = P.line_space(100, 200, g).target(g)
    src = sample(SourceShape("disk", 0.5), 0.1)
    I = Imager(g, OPT, src, kernel_tol=0).aerial(M, 60e-9)
    sx, sy = src.frequencies(OPT.wavelength, OPT.NA)
    coeffs = A.binary_grating_coeffs(100e-9, 200e-9, 4, centre=102.5e-9)
    ref = A.grating_orders(coeffs, 200e-9, g.x, OPT, sx, sy, src.w, 60e-9)
    return (
        float(np.abs(I[0] - ref).max()),
        1e-12,
        ("rasterised 100 nm L/S vs analytic sinc diffraction orders (defocus 60 nm)"),
    )


def check_abbe_socs():
    src = sample(SourceShape("disk", 0.5), 0.1)
    M = _test_mask(G256)
    im = Imager(G256, OPT, src, kernel_tol=0)
    err = np.abs(im.abbe(M, 50e-9) - im.aerial(M, 50e-9)).max()
    return float(err), 1e-12, "Abbe vs full-rank SOCS (Hopkins TCC eigen-decomposition)"


def check_abbe_tilted():
    # source points on the FFT frequency grid: sigma multiple of df*lambda/NA
    df = 1 / G256.width
    step = df / OPT.cutoff
    src = sample(SourceShape("disk", 0.5), step, sub=4)
    M = _test_mask(G256)
    im = Imager(G256, OPT, src, pixel_correction=False)
    err = np.abs(im.abbe(M, 40e-9) - im.abbe_tilted(M, 40e-9)).max()
    return float(err), 1e-12, "shifted-pupil Abbe vs the manual's tilted-mask form"


def check_socs_truncation():
    src = sample(SourceShape("disk", 0.5), 0.1)
    M = _test_mask(G256)
    im = Imager(G256, OPT, src)  # default kernel_tol
    ref = im.abbe(M)
    err = np.abs(im.aerial(M) - ref).max()
    K = im.kernels(0.0).count
    return float(err), 1e-3, f"default SOCS truncation ({K} of {len(src)} kernels) vs Abbe"


def check_defocus_symmetry():
    src = sample(SourceShape("annulus", 0.8, sigma_in=0.5), 0.1)
    M = _test_mask(G256)
    im = Imager(G256, OPT, src)
    err = np.abs(im.aerial(M, 90e-9) - im.aerial(M, -90e-9)).max()
    return float(err), 1e-12, "I(+dz) = I(-dz) for a real mask and symmetric source"


def check_defocus_angular_spectrum():
    """Exact-defocus pupil vs optics-diffraction's angular-spectrum propagator."""
    opt = Optics(defocus_model="exact")
    M = _test_mask(G256)
    fx = np.fft.fftfreq(G256.nx, G256.dx)
    fy = np.fft.fftfreq(G256.ny, G256.dy)
    FX, FY = np.meshgrid(fx, fy)
    Mh = fft2(M)
    A0 = ifft2(pupil(opt, FX, FY, 0.0) * Mh)
    z = 150e-9
    Az = ifft2(pupil(opt, FX, FY, z) * Mh)
    H = angular_spectrum_transfer(G256, opt.wavelength, z)
    ref = ifft2(H * fft2(A0)) * np.exp(-2j * np.pi * z / opt.wavelength)
    return float(np.abs(Az - ref).max()), 1e-12, "defocused field vs optics.angular_spectrum"


def check_grid_independence():
    src = sample(SourceShape("disk", 0.5), 0.1)
    M = _test_mask(G256)
    gf = fine_grid(G256, 3)
    Ic = Imager(G256, OPT, src, kernel_tol=0).aerial(M, 30e-9)
    If = Imager(gf, OPT, src, kernel_tol=0).aerial(resample_nearest(M, 3), 30e-9)
    err = np.abs(If[::3, ::3] - Ic).max()
    return float(err), 1e-12, "pixel-aligned mask on 5 nm and 5/3 nm grids (pixel factor)"


def check_rasterization():
    r = Rect(-123.4e-9, 211.7e-9, -77.7e-9, 95.3e-9)
    a = rasterize([r], G256, periodic=False).sum() * G256.pixel_area
    return float(abs(a - r.area) / r.area), 1e-12, "area-weighted rasterisation conserves area"


def check_cd_metrology():
    g = G256
    X, _ = g.mesh()
    p = g.width / 5
    I = 0.5 + 0.4 * np.cos(2 * np.pi * X / p)
    level = 0.62
    cd_exact = p * np.arccos((level - 0.5) / 0.4) / np.pi
    site = CDSite("c", 0.0, 0.0, "x", cd_exact)
    cd = measure_cd(I - level, g, site)["cd"]
    return float(abs(cd - cd_exact) * 1e9), 1e-6, "CD of a cosine profile vs arccos formula [nm]"


def check_epe_interpolation():
    """Cubic EPE vs exact band-limited edge position on a real aerial image [nm]."""
    g = G256
    src = sample(SourceShape("disk", 0.5), 0.1)
    p = P.make("iso_trench", 1)
    T = p.target(g)
    I = Imager(g, OPT, src).aerial(T)
    V = I - 0.297
    s = edge_samples(T, g)
    e, _ = epe(V, g, s)
    # exact: Newton on the trigonometric interpolant along each vertical-edge row
    from .metrics import fourier_eval

    worst = 0.0
    for k in np.nonzero(s.orient == 0)[0][:20]:
        row = (int(round(s.along[k] / g.dy)) + g.ny // 2) % g.ny
        v = V[row]
        x = s.edge[k] / g.dx + g.nx // 2 + e[k] / g.dx * s.normal[k]
        for _ in range(6):
            x -= fourier_eval(v, np.array([x]))[0] / fourier_eval(v, np.array([x]), True)[0]
        exact = ((x - g.nx // 2) * g.dx - s.edge[k]) * s.normal[k]
        worst = max(worst, abs(exact - e[k]))
    return worst * 1e9, 1e-3, "cubic EPE vs exact (Fourier) edge position [nm]"


def _grad_setup():
    g = Grid.square(32, 10e-9)
    im = Imager(g, OPT, sample(SourceShape("disk", 0.5), 0.2))
    R = ResistModel(0.5, 1.7, diffusion=8e-9)
    T = rasterize([Rect.centered(0, 0, 100e-9, 160e-9)], g)
    rng = np.random.default_rng(0)
    th = np.clip(T * 0.8 + 0.1 + 0.05 * rng.standard_normal(T.shape), 0, 1)
    cfg = ILTConfig(corners=default_corners(), tv_weight=0.003, bin_weight=0.05, filter_sigma=12e-9)
    return g, im, R, T, th, cfg, rng


def _objective(th, T, im, R, cfg, beta, kappa):
    m, vjp = design_map(th, im, cfg.filter_sigma, kappa)
    L, gm, _ = loss_and_grad(m, T, im, R, cfg, beta)
    return L, vjp(gm)


def check_gradient_fd():
    g, im, R, T, th, cfg, rng = _grad_setup()
    L, G = _objective(th, T, im, R, cfg, 30.0, 9.0)
    h = 1e-6
    worst = 0.0
    for _ in range(12):
        d = rng.standard_normal(th.shape)
        fd = (
            _objective(th + h * d, T, im, R, cfg, 30.0, 9.0)[0]
            - _objective(th - h * d, T, im, R, cfg, 30.0, 9.0)[0]
        ) / (2 * h)
        worst = max(worst, abs(fd - np.sum(G * d)) / abs(fd))
    return worst, 1e-3, "adjoint ILT gradient vs central differences (12 directions)"


def check_gradient_torch():
    from .torch_model import HAVE_TORCH, torch_loss_and_grad

    if not HAVE_TORCH:
        return None, 1e-10, "PyTorch not installed: skipped"
    g, im, R, T, th, cfg, _ = _grad_setup()
    L, G = _objective(th, T, im, R, cfg, 30.0, 9.0)
    Lt, Gt = torch_loss_and_grad(th, T, im, R, cfg, 30.0, 9.0)
    return float(np.abs(G - Gt).max() / np.abs(Gt).max()), 1e-10, "adjoint vs PyTorch autograd"


@dataclass
class Check:
    key: str
    title: str
    fn: Callable


CHECKS = [
    Check("clear_field", "Uniform clear mask", check_clear_field),
    Check("coherent_sinusoid", "Coherent sinusoidal grating", check_coherent_sinusoid),
    Check("coherent_cutoff", "Coherent cut-off NA/lambda", check_coherent_cutoff),
    Check("partial_coherence", "Partial coherence vs continuous source", check_partial_coherence),
    Check("source_refinement", "Source-sampling refinement", check_source_refinement),
    Check("binary_grating", "Binary grating vs diffraction orders", check_binary_grating),
    Check("abbe_socs", "Abbe = full-rank SOCS", check_abbe_socs),
    Check("abbe_tilted", "Shifted pupil = tilted mask", check_abbe_tilted),
    Check("socs_truncation", "SOCS truncation error", check_socs_truncation),
    Check("defocus_symmetry", "Defocus symmetry", check_defocus_symmetry),
    Check(
        "defocus_angular_spectrum",
        "Defocus vs optics-diffraction propagator",
        check_defocus_angular_spectrum,
    ),
    Check("grid_independence", "Grid independence (pixel factor)", check_grid_independence),
    Check("rasterization", "Rasterisation area", check_rasterization),
    Check("cd_metrology", "CD metrology on a cosine", check_cd_metrology),
    Check("epe_interpolation", "EPE interpolation accuracy", check_epe_interpolation),
    Check("gradient_fd", "ILT gradient vs finite differences", check_gradient_fd),
    Check("gradient_torch", "ILT gradient vs PyTorch autograd", check_gradient_torch),
]


def run_validation(progress=None) -> list[dict]:
    """Run every check; ``progress(i, n, title)`` is called before each."""
    rows = []
    for i, c in enumerate(CHECKS):
        if progress is not None:
            progress(i, len(CHECKS), c.title)
        t0 = time.perf_counter()
        measured, tol, detail = c.fn()
        rows.append(
            {
                "key": c.key,
                "check": c.title,
                "measured": measured,
                "tolerance": tol,
                "passed": None if measured is None else bool(measured <= tol),
                "detail": detail,
                "seconds": time.perf_counter() - t0,
            }
        )
    return rows
