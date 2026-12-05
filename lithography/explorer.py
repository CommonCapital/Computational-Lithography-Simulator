"""Front-end logic (no Streamlit): parameter checks, set-up, imaging, process window, OPC/ILT.

The Streamlit app (``app/streamlit_app.py``) is a thin layer over these
functions, so everything the user can click is also unit-tested.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field, replace

import numpy as np
from optics import Grid

from . import patterns as P
from .evaluation import EvalSettings, Evaluator
from .geometry import from_image
from .ilt import Corner, ILTConfig, default_corners
from .imaging import Imager
from .metrics import CDSite, edge_samples, epe, epe_stats, iou, measure_cd, topology
from .model import Setup
from .optimize import MethodResult, optimize_pattern
from .process_window import anchored, cd_sweep, dose_latitude, el_dof
from .pupil import Optics
from .resist import ResistModel
from .source import SHAPES, SourceShape, sample

NM = 1e-9
WAVELENGTHS = {
    "ArF 193 nm": 193e-9,
    "KrF 248 nm": 248e-9,
    "i-line 365 nm": 365e-9,
    "EUV-like 13.5 nm": 13.5e-9,
}
PATTERNS = ("line/space",) + P.FAMILIES + ("upload",)
TILE = 256


@dataclass
class Params:
    wavelength: float = 193e-9
    NA: float = 0.85
    source: str = "disk"
    sigma: float = 0.5
    sigma_in: float = 0.5
    pole_center: float = 0.6
    pole_radius: float = 0.2
    source_step: float = 0.1
    focus: float = 0.0  # [m]
    z9_spherical: float = 0.0  # waves RMS
    z8_coma: float = 0.0
    pixel: float = 5e-9
    pattern: str = "line/space"
    seed: int = 0
    space_nm: int = 100
    pitch_nm: int = 200
    upload: np.ndarray | None = field(default=None, repr=False)
    threshold: float = 0.5
    dose_mode: str = "anchor"  # "anchor" or "manual"
    dose: float = 1.0
    diffusion: float = 0.0  # [m]


def validate_params(p: Params) -> list[str]:
    """Human-readable problems with ``p`` (empty list = OK)."""
    err = []
    if not (0.1 <= p.NA <= 0.95):
        err.append("NA must be between 0.1 and 0.95 (dry projection optics).")
    if p.source not in SHAPES:
        err.append(f"Unknown source '{p.source}'.")
    if p.source in ("annulus", "quasar") and not (0 <= p.sigma_in < p.sigma):
        err.append("Inner sigma must be smaller than the outer sigma.")
    if not (0.02 <= p.source_step <= 0.5):
        err.append("Source sampling step must be between 0.02 and 0.5.")
    if p.pattern == "line/space":
        if p.space_nm <= 0 or p.space_nm >= p.pitch_nm:
            err.append("Space must be positive and smaller than the pitch.")
        px = p.pixel / NM
        if (p.pitch_nm / px) % 1 or (p.space_nm / px) % 1:
            err.append(f"Pitch and space must be multiples of the {px:g} nm pixel.")
        elif p.pitch_nm / px > TILE:
            err.append("Pitch is larger than the simulation tile.")
    elif p.pattern == "upload":
        if p.upload is None:
            err.append("Upload a black/white image of the target (white = cleared).")
    elif p.pattern in P.FAMILIES:
        if abs(p.pixel - 5e-9) > 1e-15:
            err.append("Procedural pattern families are drawn on the 5 nm design grid.")
    else:
        err.append(f"Unknown pattern '{p.pattern}'.")
    reach = (
        (1 + (max(p.sigma, p.pole_center + p.pole_radius) if p.source != "coherent" else 0))
        * p.NA
        / p.wavelength
    )
    if reach >= 1 / (2 * p.pixel):
        err.append("Pixel too coarse for this wavelength/NA: choose a smaller pixel.")
    if p.dose_mode == "manual" and not (0.1 <= p.dose <= 5):
        err.append("Dose must be between 0.1 and 5.")
    if not (0.05 <= p.threshold <= 0.95):
        err.append("Threshold must be between 0.05 and 0.95.")
    return err


def make_pattern(p: Params) -> tuple[Grid, P.Pattern]:
    if p.pattern == "line/space":
        per = int(TILE * p.pixel / NM // p.pitch_nm)
        nx = int(round(per * p.pitch_nm * NM / p.pixel))
        g = Grid(nx, 64, p.pixel, p.pixel)
        return g, P.line_space(p.space_nm, p.pitch_nm, g)
    g = Grid.square(TILE, p.pixel)
    if p.pattern == "upload":
        T = _fit_upload(p.upload, g.shape)
        return g, P.Pattern("upload", "upload", [], [], {"target": T})
    return g, P.make(p.pattern, p.seed)


def _fit_upload(img: np.ndarray, shape) -> np.ndarray:
    """Binary target from an uploaded image, nearest-resampled onto the tile (cleared = white)."""
    T = from_image(img)
    ys = (np.arange(shape[0]) * T.shape[0] / shape[0]).astype(int)
    xs = (np.arange(shape[1]) * T.shape[1] / shape[1]).astype(int)
    return T[np.ix_(ys, xs)][::-1]  # image rows go down, y goes up


def target_of(S: Setup) -> np.ndarray:
    if S.pattern.family == "upload":
        return S.pattern.params["target"]
    return S.pattern.target(S.grid)


def build_setup(p: Params, kernel_tol: float = 1e-2) -> Setup:
    errs = validate_params(p)
    if errs:
        raise ValueError(" ".join(errs))
    g, pat = make_pattern(p)
    o = Optics(
        p.wavelength, p.NA, zernike={k: v for k, v in ((9, p.z9_spherical), (8, p.z8_coma)) if v}
    )
    shape = SourceShape(
        p.source,
        sigma=p.sigma,
        sigma_in=p.sigma_in,
        pole_center=p.pole_center,
        pole_radius=p.pole_radius,
    )
    src = sample(shape, p.source_step)
    im = Imager(g, o, src, kernel_tol=kernel_tol)
    R = ResistModel(p.threshold, p.dose if p.dose_mode == "manual" else 1.0, p.diffusion)
    S = Setup(g, o, shape, src, im, R, pat)
    if p.dose_mode == "anchor":
        if p.pattern == "line/space":
            ref, site = target_of(S), pat.sites[0]
        else:
            a = P.anchor_trenches()
            ref, site = a.target(g), a.sites[0]
        try:
            S = replace(S, resist=anchored(R, im, ref, site))
        except ValueError as e:  # no contrast at all: keep the manual dose
            raise ValueError(
                "The anchor feature does not image (no contrast) with these "
                "optics, so no dose-to-size exists. Use a manual dose."
            ) from e
    return S


@dataclass
class ImageResult:
    setup: Setup
    target: np.ndarray
    aerial: np.ndarray
    latent: np.ndarray
    metrics: dict
    seconds: float


def simulate_image(p: Params) -> ImageResult:
    t0 = time.perf_counter()
    S = build_setup(p)
    g, R = S.grid, S.resist
    T = target_of(S)
    I = S.imager.aerial(T, p.focus)
    V = R.latent(I, g)
    m = {
        "Source points": len(S.source),
        "SOCS kernels": S.imager.kernels(p.focus).count,
        "Nominal dose (rel. to Eth)": R.dose,
        "Clearing level I/I_clear": R.level,
        "I max": float(I.max()),
        "I min": float(I.min()),
        "IoU printed vs target": iou(V >= 0, T),
        "Topology OK": topology(V >= 0, T)["ok"],
    }
    for site in S.pattern.sites:
        r = measure_cd(V, g, site, I)
        m[f"CD '{site.name}' [nm]"] = np.nan if r["missing"] or r["bridged"] else r["cd"] / NM
        m[f"NILS '{site.name}'"] = r["nils"]
    if S.pattern.family != "line_space" and T.any():
        e, miss = epe(V, g, edge_samples(T, g))
        st = epe_stats(e, miss)
        m["EPE rms [nm]"] = st["epe_rms_nm"]
        m["EPE max [nm]"] = st["epe_max_nm"]
        m["EPE sites missing"] = st["epe_missing"]
    m["k1 (half-pitch)"] = (
        p.pitch_nm / 2 * NM * p.NA / p.wavelength if p.pattern == "line/space" else np.nan
    )
    return ImageResult(S, T, I, V, m, time.perf_counter() - t0)


@dataclass
class PWResult:
    focus: np.ndarray
    dose: np.ndarray
    cd: np.ndarray
    target: float
    d_lo: np.ndarray
    d_hi: np.ndarray
    frontier: np.ndarray
    dof: dict
    seconds: float


def process_window(
    p: Params,
    focus_range: float = 150e-9,
    n_focus: int = 13,
    dose_range: float = 0.10,
    n_dose: int = 11,
) -> PWResult:
    """Bossung / FEM / EL-DOF at the pattern's first CD site."""
    t0 = time.perf_counter()
    S = build_setup(p)
    if not S.pattern.sites:
        raise ValueError("This pattern has no CD site to measure.")
    site = S.pattern.sites[0]
    T = target_of(S)
    focus = np.linspace(-focus_range, focus_range, n_focus)
    dose = np.linspace(1 - dose_range, 1 + dose_range, n_dose)
    sw = cd_sweep(S.imager, T, site, S.resist, focus, dose)
    fine = np.linspace(-focus_range, focus_range, 4 * n_focus + 1)
    lo, hi = dose_latitude(S.imager, T, site, S.resist, fine, 0.10)
    levels = np.array([0.05, 0.08, 0.10])
    dof, frontier = el_dof(fine, lo, hi, levels)
    return PWResult(
        focus,
        dose,
        sw.cd,
        site.target,
        lo,
        hi,
        frontier,
        {f"DOF @ EL {int(l * 100)} % [nm]": d / NM for l, d in zip(levels, dof, strict=True)},
        time.perf_counter() - t0,
    )


@dataclass
class OptResult:
    setup: Setup
    results: dict[str, MethodResult]
    seconds: float


def optimize(
    p: Params,
    methods=("baseline", "opc", "ilt"),
    opc_iterations: int = 20,
    ilt_iterations: int = 100,
    multi_corner: bool = True,
    filter_sigma: float = 16e-9,
    progress=None,
) -> OptResult:
    """Run the selected mask-correction methods; fast evaluation (optimisation grid)."""
    if p.pattern not in P.FAMILIES:
        raise ValueError("OPC/ILT runs on the procedural 2D pattern families.")
    t0 = time.perf_counter()
    S = build_setup(p, kernel_tol=3e-2)
    ev = Evaluator(
        S.grid,
        S.optics,
        S.source,
        S.resist,
        EvalSettings(
            factor=1, focus=np.linspace(-150e-9, 150e-9, 7), dose=np.linspace(0.9, 1.1, 5)
        ),
    )
    cfg = ILTConfig(
        iterations=ilt_iterations,
        filter_sigma=filter_sigma,
        corners=default_corners() if multi_corner else [Corner()],
    )
    res = optimize_pattern(
        S, ev, list(methods), {"iterations": opc_iterations}, cfg, progress=progress
    )
    return OptResult(S, res, time.perf_counter() - t0)


def metrics_table(res: dict[str, MethodResult]) -> list[dict]:
    keys = {
        "epe_rms_nm": "EPE rms [nm]",
        "epe_p95_nm": "EPE P95 [nm]",
        "iou": "IoU",
        "pw_pass_fraction": "PW pass (CD +-10 %)",
        "pw_pass_epe10": "PW pass (EPE 10 nm)",
        "pvband_nm": "PV band [nm]",
        "mrc_violations": "MRC violations",
        "vertices": "vertices",
        "evaluations": "image evaluations",
        "runtime_s": "runtime [s]",
    }
    return [{"method": n, **{v: r.metrics.get(k) for k, v in keys.items()}} for n, r in res.items()]


def masks_npz(res: OptResult) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        target=target_of(res.setup),
        pixel_m=res.setup.grid.dx,
        **{f"mask_{k}": v.mask for k, v in res.results.items()},
    )
    return buf.getvalue()


def image_csv(r: ImageResult) -> str:
    s = io.StringIO()
    row = r.latent.shape[0] // 2
    s.write("x_nm,aerial,latent,target\n")
    for x, a, v, t in zip(
        r.setup.grid.x / NM, r.aerial[row], r.latent[row], r.target[row], strict=True
    ):
        s.write(f"{x:.3f},{a:.8f},{v:.8f},{t:.0f}\n")
    return s.getvalue()


CDSite = CDSite  # re-export for the app
