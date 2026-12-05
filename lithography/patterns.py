"""Procedural test patterns (all dimensions snapped to a 5 nm design grid).

Every pattern lists the regions that should be **cleared** (dark-field mask
openings: trenches and contact holes), the CD sites to measure, its geometry
family and its data split. Families are split as a whole between *tuning*
(used to choose regulariser weights) and *held-out* (used only for the
reported comparison), so near-duplicates cannot leak between the two.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from optics import Grid

from .geometry import Rect, rasterize
from .metrics import CDSite

NM = 1e-9
DESIGN_GRID = 5 * NM

TUNING_FAMILIES = ("dense_trenches", "iso_trench")
HELDOUT_FAMILIES = ("line_ends", "elbows", "contacts", "tees", "random_clip")
FAMILIES = TUNING_FAMILIES + HELDOUT_FAMILIES


@dataclass
class Pattern:
    """A target layout: cleared rectangles, CD sites and metadata."""

    name: str
    family: str
    rects: list[Rect]
    sites: list[CDSite] = field(default_factory=list)
    params: dict = field(default_factory=dict)

    @property
    def split(self) -> str:
        return "tuning" if self.family in TUNING_FAMILIES else "heldout"

    def target(self, grid: Grid) -> np.ndarray:
        return rasterize(self.rects, grid)


def _snap(v: float) -> float:
    """Snap to the design grid, whose lines are the 5 nm pixel *boundaries*.

    Grids are pixel-centred (origin at a pixel centre), so pixel boundaries sit
    at ``(k + 1/2) * 5 nm``. Every coordinate moves by the same rule, so widths
    that are multiples of 5 nm are preserved.
    """
    return (np.floor(v / DESIGN_GRID + 1e-9) + 0.5) * DESIGN_GRID


def _r(cx, cy, w, h) -> Rect:
    """Rectangle from centre and size given in nm, snapped to the design grid."""
    return Rect(
        _snap((cx - w / 2) * NM),
        _snap((cx + w / 2) * NM),
        _snap((cy - h / 2) * NM),
        _snap((cy + h / 2) * NM),
    )


def _pick(rng: np.random.Generator, lo: int, hi: int) -> int:
    """Uniform multiple of 5 nm in ``[lo, hi]``."""
    return int(rng.integers(lo // 5, hi // 5 + 1) * 5)


# ------------------------------------------------------------------ families
def line_space(space_nm: float, pitch_nm: float, grid: Grid) -> Pattern:
    """Periodic vertical line/space grating filling the tile (the manual benchmark).

    The cleared regions are the spaces; the resist line of width
    ``pitch - space`` is centred at ``x = 0`` and is the CD site.
    """
    L = grid.width / NM
    n = L / pitch_nm
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"tile width {L:.1f} nm is not a multiple of the pitch {pitch_nm} nm")
    H = grid.height / NM
    h = grid.dx / 2 / NM  # half-pixel shift puts the edges on pixel boundaries
    rects = [
        Rect(
            (k * pitch_nm + pitch_nm / 2 - space_nm / 2 + h) * NM,
            (k * pitch_nm + pitch_nm / 2 + space_nm / 2 + h) * NM,
            (-H / 2 - h) * NM,
            (H / 2 - h) * NM,
        )
        for k in range(-int(round(n)) // 2, int(round(n)) // 2 + 1)
    ]
    # remove duplicates that coincide modulo the period
    uniq, seen = [], set()
    for r in rects:
        key = round(((r.x0 / NM) % L) * 1000)
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    line = pitch_nm - space_nm
    site = CDSite("line", h * NM, 0.0, "x", line * NM, tone="remaining")
    return Pattern(
        f"ls_{int(line)}_{int(pitch_nm)}",
        "line_space",
        uniq,
        [site],
        {"space_nm": space_nm, "pitch_nm": pitch_nm, "line_nm": line},
    )


def anchor_trenches() -> Pattern:
    """Dose anchor for the 2D benchmarks: five 100 nm trenches at 200 nm pitch, 700 nm long.

    The nominal dose of every 2D experiment is the dose that prints the
    centre trench at 100 nm at best focus.
    """
    rects = [_r(k * 200, 0, 100, 700) for k in range(-2, 3)]
    cx = rects[2].x0 + rects[2].width / 2
    return Pattern("anchor", "anchor", rects, [CDSite("center", cx, 0.0, "x", 100 * NM)])


def dense_trenches(rng: np.random.Generator) -> Pattern:
    w = _pick(rng, 80, 120)
    s = _pick(rng, w, int(1.5 * w))
    n = int(rng.integers(3, 6))
    length = _pick(rng, 500, 800)
    p = w + s
    x0 = -(n - 1) * p / 2
    rects = [_r(x0 + k * p, 0, w, length) for k in range(n)]
    mid = n // 2
    sites = [
        CDSite("center", rects[mid].x0 + rects[mid].width / 2, 0, "x", w * NM),
        CDSite("edge", rects[0].x0 + rects[0].width / 2, 0, "x", w * NM),
    ]
    return Pattern("", "dense_trenches", rects, sites, {"w": w, "s": s, "n": n, "L": length})


def iso_trench(rng: np.random.Generator) -> Pattern:
    w = _pick(rng, 80, 130)
    length = _pick(rng, 400, 800)
    rects = [_r(0, 0, w, length)]
    return Pattern(
        "", "iso_trench", rects, [CDSite("center", 0, 0, "x", w * NM)], {"w": w, "L": length}
    )


def line_ends(rng: np.random.Generator) -> Pattern:
    w = _pick(rng, 90, 120)
    gap = _pick(rng, 90, 150)
    arm = _pick(rng, 300, 400)
    c = (gap + arm) / 2
    rects = [_r(-c, 0, arm, w), _r(c, 0, arm, w)]
    sites = [
        CDSite("gap", 0, 0, "x", gap * NM, tone="remaining"),
        CDSite("arm", -c * NM, 0, "y", w * NM),
    ]
    return Pattern("", "line_ends", rects, sites, {"w": w, "gap": gap, "arm": arm})


def elbows(rng: np.random.Generator) -> Pattern:
    w = _pick(rng, 90, 120)
    a = _pick(rng, 300, 450)
    b = _pick(rng, 300, 450)
    # L-shape: horizontal arm along +x from the corner, vertical arm along +y
    ox, oy = -a / 2, -b / 2
    rects = [_r(ox + a / 2, oy, a + w, w), _r(ox, oy + b / 2, w, b + w)]
    sites = [
        CDSite("h_arm", (ox + a / 2 + w / 2) * NM, oy * NM, "y", w * NM),
        CDSite("v_arm", ox * NM, (oy + b / 2 + w / 2) * NM, "x", w * NM),
    ]
    return Pattern("", "elbows", rects, sites, {"w": w, "a": a, "b": b})


def contacts(rng: np.random.Generator) -> Pattern:
    c = _pick(rng, 100, 140)
    k = int(rng.integers(1, 4))
    pitch = _pick(rng, 2 * c, int(2.6 * c))
    off = -(k - 1) * pitch / 2
    rects = [_r(off + i * pitch, off + j * pitch, c, c) for i in range(k) for j in range(k)]
    sites = [CDSite("corner_hole", (off) * NM, (off) * NM, "x", c * NM)]
    if k > 1:
        mid = (k - 1) // 2
        sites.append(
            CDSite("mid_hole", (off + mid * pitch) * NM, (off + mid * pitch) * NM, "x", c * NM)
        )
    return Pattern("", "contacts", rects, sites, {"c": c, "k": k, "pitch": pitch})


def tees(rng: np.random.Generator) -> Pattern:
    w = _pick(rng, 90, 120)
    top = _pick(rng, 400, 600)
    stem = _pick(rng, 250, 400)
    rects = [_r(0, stem / 2, top, w), _r(0, 0, w, stem)]
    sites = [
        CDSite("stem", 0, -stem / 4 * NM, "x", w * NM),
        CDSite("bar", -top / 3 * NM, stem / 2 * NM, "y", w * NM),
    ]
    return Pattern("", "tees", rects, sites, {"w": w, "top": top, "stem": stem})


def random_clip(rng: np.random.Generator) -> Pattern:
    """Random Manhattan wiring on 200 nm tracks (width 90-110 nm, gaps >= 100 nm).

    Three horizontal tracks carry random segments; one vertical jog joins the
    middle track to the upper one. Draws that violate the 40 nm mask rules
    (e.g. a jog ending just short of a wire) are rejected and redrawn.
    """
    from .metrics import mrc

    check = Grid.square(256, 5 * NM)
    while True:
        w = _pick(rng, 90, 110)
        rects: list[Rect] = []
        sites: list[CDSite] = []
        for t in (-200, 0, 200):
            x = -400.0
            while x < 400:
                seg = min(_pick(rng, 150, 450), 400 - x)
                if seg >= 120 and rng.random() < 0.75:
                    rects.append(_r(x + seg / 2, t, seg, w))
                    if not sites:
                        sites.append(
                            CDSite(
                                "wire",
                                _snap((x + seg / 2) * NM),
                                _snap(t * NM) - 2.5 * NM,
                                "y",
                                w * NM,
                            )
                        )
                x += seg + _pick(rng, 100, 200)
        jx = _pick(rng, -200, 200)
        rects.append(_r(jx, 100, w, 200 + w))
        if sites and mrc(rasterize(rects, check), check, 40 * NM, 40 * NM)["violations"] == 0:
            return Pattern("", "random_clip", rects, sites, {"w": w})


_GENERATORS = {
    "dense_trenches": dense_trenches,
    "iso_trench": iso_trench,
    "line_ends": line_ends,
    "elbows": elbows,
    "contacts": contacts,
    "tees": tees,
    "random_clip": random_clip,
}


def make(family: str, seed: int = 0) -> Pattern:
    """One pattern of ``family`` from a seeded generator."""
    if family not in _GENERATORS:
        raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")
    rng = np.random.default_rng(seed)
    p = _GENERATORS[family](rng)
    p.name = f"{family}_{seed}"
    return p


def dataset(n_per_family: int = 4, seed: int = 0, families=FAMILIES) -> list[Pattern]:
    """``n_per_family`` patterns of each family with reproducible seeds."""
    out = []
    for fi, fam in enumerate(families):
        for k in range(n_per_family):
            out.append(make(fam, seed=1000 * seed + 100 * fi + k))
    return out
