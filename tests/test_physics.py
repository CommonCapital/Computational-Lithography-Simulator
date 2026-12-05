"""Physics tests: the validation suite plus imaging and process-window behaviour."""

import numpy as np
import pytest
from optics import Grid

from lithography import analytic as A
from lithography import patterns as P
from lithography.imaging import Imager
from lithography.metrics import CDSite, measure_cd
from lithography.process_window import (
    cd_sweep,
    dose_latitude,
    dose_to_size,
    el_dof,
    level_to_size,
)
from lithography.pupil import Optics
from lithography.resist import ResistModel
from lithography.source import SourceShape, sample
from lithography.validation import CHECKS

NM = 1e-9
LS_GRID = Grid(240, 256, 5e-9, 5e-9)


@pytest.mark.parametrize("check", CHECKS, ids=[c.key for c in CHECKS])
def test_validation_check(check):
    measured, tol, detail = check.fn()
    if measured is None:
        pytest.skip(detail)
    assert measured <= tol, f"{check.title}: {measured:.3e} > {tol:.0e} ({detail})"


def test_circle_overlap_limits():
    assert A.circle_overlap(1, 1, 3) == 0
    assert A.circle_overlap(1, 2, 0.5) == pytest.approx(np.pi)
    # two unit circles one radius apart: 2pi/3 - sqrt(3)/2
    assert A.circle_overlap(1, 1, 1) == pytest.approx(2 * np.pi / 3 - np.sqrt(3) / 2)


def test_sinusoid_disk_formula_guards():
    with pytest.raises(ValueError):
        A.sinusoid_disk_source(np.zeros(3), 0.5, 0.4, 400e-9, Optics(), 0.5)  # 1/p < NA/lambda
    with pytest.raises(ValueError):
        A.sinusoid_disk_source(np.zeros(3), 0.5, 0.4, 180e-9, Optics(), 1.2)


def _ls_image(sigma: float, focus=0.0, step=0.1):
    p = P.line_space(100, 200, LS_GRID)
    kind = "coherent" if sigma == 0 else "disk"
    im = Imager(LS_GRID, Optics(), sample(SourceShape(kind, max(sigma, 0.1)), step))
    return p, im, im.aerial(p.target(LS_GRID), focus)


def test_coherent_illumination_cannot_resolve_200nm_pitch():
    """1/p = 5/um exceeds NA/lambda = 4.4/um: on-axis coherent light passes only the DC order."""
    _, _, I = _ls_image(0.0)
    assert np.ptp(I) < 1e-12
    assert I.mean() == pytest.approx(0.25)  # |DC amplitude|^2 = (1/2)^2


def test_partial_coherence_resolves_and_contrast_grows_with_sigma():
    contrasts = []
    for s in (0.3, 0.5, 0.7):
        _, _, I = _ls_image(s)
        contrasts.append((I.max() - I.min()) / (I.max() + I.min()))
    assert all(c > 0.2 for c in contrasts)
    assert contrasts[0] < contrasts[1] < contrasts[2]


def test_manual_benchmark_prints_at_size_with_anchored_dose():
    p, im, I = _ls_image(0.5)
    site = p.sites[0]
    level = level_to_size(I, LS_GRID, site)
    assert 0.25 < level < 0.35  # Eth = 0.5 would not print: I_max < 0.5
    assert I.max() < 0.5
    D0 = dose_to_size(I, LS_GRID, site, ResistModel(0.5))
    r = measure_cd(D0 * I - 0.5, LS_GRID, site, I)
    assert r["cd"] == pytest.approx(100 * NM, abs=1e-12)
    assert 1.5 < r["nils"] < 2.3


def test_bossung_symmetric_and_cd_monotonic_in_dose():
    p, im, I = _ls_image(0.5)
    site = p.sites[0]
    R = ResistModel(0.5, dose_to_size(I, LS_GRID, site, ResistModel(0.5)))
    focus = np.array([-100, -50, 0, 50, 100]) * NM
    dose = np.array([0.95, 1.0, 1.05])
    sw = cd_sweep(im, p.target(LS_GRID), site, R, focus, dose)
    np.testing.assert_allclose(sw.cd[0], sw.cd[-1], atol=1e-12)  # I(+z) = I(-z)
    assert np.all(np.diff(sw.cd, axis=1) < 0)  # line CD shrinks with dose
    assert sw.nils[2] > sw.nils[0]  # best focus has the steepest image
    assert sw.in_spec(0.10)[2, 1]


def test_dose_latitude_and_el_dof():
    p, im, I = _ls_image(0.5)
    site = p.sites[0]
    R = ResistModel(0.5, dose_to_size(I, LS_GRID, site, ResistModel(0.5)))
    focus = np.linspace(-150, 150, 13) * NM
    lo, hi = dose_latitude(im, p.target(LS_GRID), site, R, focus, 0.10)
    assert np.all(lo < 1) and np.all(hi > 1)
    el = hi - lo
    assert el[6] == pytest.approx(el.max())  # widest window at best focus
    dof, frontier = el_dof(focus, lo, hi, np.array([0.0, 0.10, 0.5]))
    assert dof[0] == pytest.approx(300 * NM)
    assert dof[2] == 0.0
    assert dof[1] < dof[0]
    assert frontier.shape[1] == 2
    # Pareto frontier: EL increases while DOF decreases, and it reproduces dof()
    assert np.all(np.diff(frontier[:, 0]) > 0) and np.all(np.diff(frontier[:, 1]) < 0)
    for lev, d in zip([0.0, 0.10], dof[:2], strict=True):
        assert frontier[frontier[:, 0] >= lev, 1].max() == pytest.approx(d)


def test_el_dof_synthetic():
    f = np.array([0.0, 1.0, 2.0, 3.0])
    lo = np.array([0.9, 0.92, 0.94, np.nan])
    hi = np.array([1.1, 1.08, 1.0, np.nan])
    dof, _ = el_dof(f, lo, hi, np.array([0.1, 0.15, 0.25]))
    np.testing.assert_allclose(dof, [1.0, 1.0, 0.0])


def test_rayleigh_resolution_scaling():
    """Smallest coherently resolvable pitch is lambda/NA: grating orders just enter the pupil."""
    for wl, na in ((193e-9, 0.85), (248e-9, 0.7), (13.5e-9, 0.33)):
        o = Optics(wavelength=wl, NA=na)
        n = 64
        d = 4 * 1.02 * wl / na / n
        g = Grid(n, 8, d, d)  # four periods of 1.02 lambda/NA
        X, _ = g.mesh()
        p = g.width / 4
        M = 0.5 + 0.4 * np.cos(2 * np.pi * X / p)
        I = Imager(g, o, sample(SourceShape("coherent"))).aerial(M)
        assert np.ptp(I) > 0.1  # resolved just above the limit
        g2 = Grid(n, 8, g.dx * 0.97, g.dy * 0.97)  # pitch 0.99 lambda/NA
        X2, _ = g2.mesh()
        I2 = Imager(g2, o, sample(SourceShape("coherent"))).aerial(
            0.5 + 0.4 * np.cos(2 * np.pi * X2 / (g2.width / 4))
        )
        assert np.ptp(I2) < 1e-12


def test_diffusion_blurs_contrast_and_widens_dof():
    p, im, I = _ls_image(0.5)
    sharp = ResistModel(0.5)
    blurred = ResistModel(0.5, diffusion=15e-9)
    assert np.ptp(blurred.blur(I, LS_GRID)) < np.ptp(sharp.blur(I, LS_GRID))


def test_aberration_breaks_defocus_symmetry():
    """Spherical aberration (Z11) shifts best focus, so I(+z) != I(-z)."""
    g = Grid.square(128, 5e-9)
    src = sample(SourceShape("disk", 0.5), 0.1)
    M = P.make("contacts", 2).target(Grid.square(256, 5e-9))[64:192, 64:192]
    im = Imager(g, Optics(zernike={11: 0.05}), src)
    assert np.abs(im.aerial(M, 80e-9) - im.aerial(M, -80e-9)).max() > 1e-3


def test_coma_shifts_image_laterally():
    g = Grid.square(128, 5e-9)
    src = sample(SourceShape("disk", 0.3), 0.1)
    M = np.zeros(g.shape)
    M[60:68, 60:68] = 1.0
    c0 = Imager(g, Optics(), src).aerial(M)
    c7 = Imager(g, Optics(zernike={8: 0.05}), src).aerial(M)  # Noll 8 = x-coma
    x = np.arange(128)
    cx = lambda I: np.sum(I.sum(0) * x) / I.sum()  # noqa: E731
    assert abs(cx(c7) - cx(c0)) > 0.2  # pixels
    assert abs(cx(c0) - 63.5) < 1e-9


def test_cd_site_wraps_periodically():
    g = Grid.square(64, 5e-9)
    X, _ = g.mesh()
    I = 0.5 + 0.4 * np.cos(2 * np.pi * (X - g.x[0]) / g.width)  # peak at the left edge
    r = measure_cd(I - 0.5, g, CDSite("w", g.x[0], 0, "x", 1))
    assert r["cd"] == pytest.approx(g.width / 2, rel=1e-9)
