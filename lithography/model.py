"""Build a complete lithography set-up from a config.

The set-up holds the grid, optics, source, imager, resist and pattern.

Config schema (YAML, SI units unless the key says ``_nm``)::

    grid:    {nx: 256, ny: 256, pixel: 5e-9}
    optics:  {wavelength: 193e-9, NA: 0.85, defocus_model: paraxial, zernike: {9: 0.02}}
    source:  {kind: disk, sigma: 0.5, step: 0.1}
    imaging: {kernel_tol: 1e-2, pixel_correction: true}
    resist:  {threshold: 0.5, dose: anchor, diffusion: 0}
    pattern: {type: line_space, space_nm: 100, pitch_nm: 200}
           | {type: family, family: contacts, seed: 1}
           | {type: rects, rects_nm: [[x0, x1, y0, y1], ...],
              sites: [{name, cx_nm, cy_nm, axis, target_nm, tone}]}
    anchor:  {site: <name>, pattern: {...}}   # optional; default: the pattern's
                                              # own first site

``dose: anchor`` sets the nominal dose to the dose-to-size of the anchor site
at best focus (see :mod:`lithography.process_window`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from optics import Grid

from . import patterns as P
from .geometry import Rect
from .imaging import Imager
from .metrics import CDSite
from .process_window import anchored
from .pupil import Optics
from .resist import ResistModel
from .source import SourcePoints, SourceShape
from .source import from_config as source_from_config
from .source import sample as sample_source

NM = 1e-9


@dataclass
class Setup:
    grid: Grid
    optics: Optics
    shape: SourceShape
    source: SourcePoints
    imager: Imager
    resist: ResistModel
    pattern: P.Pattern

    @property
    def target(self) -> np.ndarray:
        return self.pattern.target(self.grid)


def build_grid(cfg: dict) -> Grid:
    g = cfg.get("grid", {})
    nx = int(g.get("nx", 256))
    ny = int(g.get("ny", nx))
    d = float(g.get("pixel", 5e-9))
    return Grid(nx, ny, d, d)


def build_optics(cfg: dict) -> Optics:
    o = dict(cfg.get("optics", {}))
    z = {int(k): float(v) for k, v in (o.pop("zernike", None) or {}).items()}
    return Optics(
        wavelength=float(o.get("wavelength", 193e-9)),
        NA=float(o.get("NA", 0.85)),
        defocus_model=o.get("defocus_model", "paraxial"),
        zernike=z,
    )


def build_pattern(cfg: dict, grid: Grid) -> P.Pattern:
    p = dict(cfg.get("pattern", {"type": "line_space", "space_nm": 100, "pitch_nm": 200}))
    kind = p.get("type", "line_space")
    if kind == "line_space":
        return P.line_space(float(p.get("space_nm", 100)), float(p.get("pitch_nm", 200)), grid)
    if kind == "family":
        return P.make(p["family"], int(p.get("seed", 0)))
    if kind == "anchor_trenches":
        return P.anchor_trenches()
    if kind == "rects":
        rects = [Rect(a * NM, b * NM, c * NM, d * NM) for a, b, c, d in p["rects_nm"]]
        sites = [
            CDSite(
                s["name"],
                s["cx_nm"] * NM,
                s["cy_nm"] * NM,
                s.get("axis", "x"),
                s["target_nm"] * NM,
                s.get("tone", "cleared"),
            )
            for s in p.get("sites", [])
        ]
        return P.Pattern(p.get("name", "custom"), "custom", rects, sites)
    raise ValueError(f"unknown pattern type {kind!r}")


def build(cfg: dict) -> Setup:
    """Everything needed to image, measure and optimise one configuration."""
    grid = build_grid(cfg)
    optics = build_optics(cfg)
    shape, step = source_from_config(cfg.get("source", {"kind": "disk", "sigma": 0.5}))
    src = sample_source(shape, step)
    im_cfg = cfg.get("imaging", {})
    imager = Imager(
        grid,
        optics,
        src,
        pixel_correction=bool(im_cfg.get("pixel_correction", True)),
        kernel_tol=float(im_cfg.get("kernel_tol", 1e-2)),
        max_kernels=im_cfg.get("max_kernels"),
    )
    pattern = build_pattern(cfg, grid)
    r = cfg.get("resist", {})
    dose = r.get("dose", "anchor")
    resist = ResistModel(
        threshold=float(r.get("threshold", 0.5)),
        dose=1.0 if dose == "anchor" else float(dose),
        diffusion=float(r.get("diffusion", 0.0)),
    )
    if dose == "anchor":
        a = cfg.get("anchor") or {}
        ref = build_pattern({"pattern": a["pattern"]}, grid) if "pattern" in a else pattern
        if not ref.sites:
            raise ValueError("dose: anchor needs a pattern with at least one CD site")
        site = next((s for s in ref.sites if s.name == a.get("site")), ref.sites[0])
        resist = anchored(resist, imager, ref.target(grid), site)
    return Setup(grid, optics, shape, src, imager, resist, pattern)
