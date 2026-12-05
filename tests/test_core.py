"""Unit tests: geometry, sources, pupil, imaging plumbing, resist, metrology, patterns."""

import numpy as np
import pytest
from optics import Grid

from lithography import patterns as P
from lithography.geometry import (
    Rect,
    fine_grid,
    from_image,
    rasterize,
    rect_coverage,
    resample_nearest,
)
from lithography.imaging import Imager
from lithography.metrics import (
    CDSite,
    EdgeSamples,
    edge_runs,
    edge_samples,
    epe,
    epe_stats,
    iou,
    measure_cd,
    mrc,
    mrc_cleanup,
    topology,
    vertex_count,
)
from lithography.pupil import Optics, pixel_factor, pupil
from lithography.resist import ResistModel, sigmoid
from lithography.source import SHAPES, SourceShape, sample

NM = 1e-9


# ------------------------------------------------------------------ geometry
def test_rect_validation_and_helpers():
    with pytest.raises(ValueError):
        Rect(0, 0, 0, 1)
    r = Rect.centered(10, 20, 4, 6)
    assert (r.width, r.height, r.area) == (4, 6, 24)
    assert r.shifted(1, -1).x0 == pytest.approx(9)
    assert Rect(0.12, 1.07, 0, 1).snapped(0.1).x1 == pytest.approx(1.1)


def test_rasterize_area_exact_and_pixel_aligned_binary(grid):
    r = Rect(-101.3 * NM, 57.9 * NM, -33.3 * NM, 81.1 * NM)
    assert rasterize([r], grid, periodic=False).sum() * grid.pixel_area == pytest.approx(r.area)
    aligned = Rect(-47.5 * NM, 52.5 * NM, -97.5 * NM, 102.5 * NM)
    a = rasterize([aligned], grid)
    assert set(np.unique(a)) == {0.0, 1.0}
    assert a.sum() == 20 * 40


def test_periodic_coverage_wraps(grid):
    r = Rect(grid.x[-1] - 10 * NM, grid.x[-1] + 30 * NM, -10 * NM, 10 * NM)
    cov = rect_coverage(r, grid)
    assert cov[:, 0].sum() > 0  # part of the rectangle wraps to the left edge
    assert cov.sum() * grid.pixel_area == pytest.approx(r.area)


def test_resample_nearest_keeps_geometry(grid):
    r = Rect(-47.5 * NM, 52.5 * NM, -22.5 * NM, 37.5 * NM)
    gf = fine_grid(grid, 3)
    up = resample_nearest(rasterize([r], grid), 3)
    np.testing.assert_array_equal(up, rasterize([r], gf))
    with pytest.raises(ValueError):
        resample_nearest(np.zeros((4, 4)), 2)


def test_from_image_thresholds_rgb():
    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[1:3, 1:3] = 255
    t = from_image(img)
    assert t.sum() == 4 and t.max() == 1


# -------------------------------------------------------------------- source
@pytest.mark.parametrize("kind", SHAPES)
def test_source_weights_and_symmetry(kind):
    shape = SourceShape(kind, sigma=0.8, sigma_in=0.5, pole_center=0.6, pole_radius=0.2)
    pts = sample(shape, 0.05)
    assert pts.w.sum() == pytest.approx(1.0)
    assert np.all(pts.w > 0)
    assert pts.is_symmetric()
    assert np.all(np.hypot(pts.sx, pts.sy) <= shape.extent + 0.05)


@pytest.mark.parametrize(
    "shape",
    [
        SourceShape("disk", 0.6),
        SourceShape("annulus", 0.9, sigma_in=0.5),
        SourceShape("quasar", 0.9, sigma_in=0.6, opening_deg=40),
        SourceShape("dipole", pole_center=0.6, pole_radius=0.25),
        SourceShape("quadrupole", pole_center=0.6, pole_radius=0.2),
    ],
)
def test_source_area_formula_matches_membership(shape):
    u = (np.arange(1200) + 0.5) / 1200 * 3 - 1.5
    X, Y = np.meshgrid(u, u)
    area = shape.contains(X, Y).sum() * (3 / 1200) ** 2
    assert area == pytest.approx(shape.area(), rel=5e-3)


def test_source_validation():
    with pytest.raises(ValueError):
        SourceShape("ring")
    with pytest.raises(ValueError):
        SourceShape("annulus", 0.5, sigma_in=0.6)
    with pytest.raises(ValueError):
        sample(SourceShape("disk", 0.5), 0.0)
    assert len(sample(SourceShape("coherent"))) == 1


# --------------------------------------------------------------------- pupil
def test_pupil_cutoff_and_defocus(optics_duv):
    o = optics_duv
    f = np.array([0.0, 0.99 * o.cutoff, 1.01 * o.cutoff])
    p = pupil(o, f, np.zeros(3))
    np.testing.assert_allclose(np.abs(p), [1, 1, 0])
    z = 100e-9
    ph = np.angle(pupil(o, np.array(2e6), np.array(0.0), z))
    assert ph == pytest.approx(-np.pi * o.wavelength * z * 4e12)


def test_exact_and_paraxial_defocus_agree_at_low_frequency():
    a = Optics(defocus_model="paraxial")
    b = Optics(defocus_model="exact")
    f = np.array(0.3e6)
    pa = pupil(a, f, np.array(0.0), 200e-9)
    pb = pupil(b, f, np.array(0.0), 200e-9)
    assert abs(np.angle(pa / pb)) < 1e-3


def test_optics_validation_and_rayleigh():
    with pytest.raises(ValueError):
        Optics(NA=1.2)
    with pytest.raises(ValueError):
        Optics(defocus_model="vector")
    o = Optics()
    assert o.rayleigh_cd(0.44) == pytest.approx(0.44 * 193e-9 / 0.85)
    assert o.rayleigh_dof(1.0) == pytest.approx(193e-9 / 0.85**2)


def test_pixel_factor_dc_is_one():
    assert pixel_factor(np.array(0.0), np.array(0.0), 5e-9, 5e-9) == 1.0


# ------------------------------------------------------------------- imaging
def test_imager_rejects_coarse_pixels_and_bad_shapes(optics_duv, src):
    with pytest.raises(ValueError, match="pixel too coarse"):
        Imager(Grid.square(32, 80e-9), optics_duv, src)
    im = Imager(Grid.square(32, 10e-9), optics_duv, src)
    with pytest.raises(ValueError):
        im.aerial(np.zeros((16, 16)))
    with pytest.raises(ValueError):
        im.aerial(np.zeros((32, 32)), method="hopkins")


def test_dark_field_source_rejected(optics_duv):
    with pytest.raises(ValueError, match="dark-field"):
        Imager(
            Grid.square(64, 5e-9),
            optics_duv,
            sample(SourceShape("annulus", 1.4, sigma_in=1.1), 0.1),
        )


def test_kernels_cached_sparse_and_dense_consistent(imager):
    k = imager.kernels(0.0)
    assert imager.kernels(0.0) is k
    H = k.H
    assert H.shape == (k.count,) + imager.grid.shape
    np.testing.assert_allclose(H.reshape(k.count, -1)[:, k.idx], k.Hs)
    assert np.all(np.diff(k.weights) <= 1e-15)  # descending eigenvalues
    assert 0 <= k.discarded <= 3e-2


def test_aerial_nonnegative_and_band_limited(imager, grid):
    T = P.make("elbows", 0).target(grid)
    I = imager.aerial(T)
    assert I.min() >= -1e-14
    F = np.abs(np.fft.fft2(I))
    fx = np.fft.fftfreq(grid.nx, grid.dx)
    FX, FY = np.meshgrid(fx, fx)
    beyond = np.hypot(FX, FY) > 2.01 * (imager.optics.cutoff * 1.5)
    assert F[beyond].max() < 1e-9 * F.max()


def test_vjp_matches_finite_difference(rng):
    g = Grid.square(32, 10e-9)
    im = Imager(g, Optics(), sample(SourceShape("disk", 0.5), 0.2))
    M = rng.random(g.shape)
    W = rng.standard_normal(g.shape)
    I, vjp = im.aerial_vjp(M)
    grad = vjp(W)
    d = rng.standard_normal(g.shape)
    h = 1e-6
    fd = (np.sum(W * im.aerial(M + h * d)) - np.sum(W * im.aerial(M - h * d))) / (2 * h)
    assert np.sum(grad * d) == pytest.approx(fd, rel=1e-7)


# -------------------------------------------------------------------- resist
def test_sigmoid_stable_for_large_arguments():
    z = np.array([-1e4, -10.0, 0.0, 10.0, 1e4])
    s = sigmoid(z)
    assert np.all(np.isfinite(s))
    assert s[0] == 0.0 and s[-1] == 1.0 and s[2] == 0.5


def test_resist_models(grid, rng):
    I = rng.random(grid.shape)
    r = ResistModel(0.5, 1.2, diffusion=10e-9)
    Ib = r.blur(I, grid)
    assert Ib.mean() == pytest.approx(I.mean())
    assert Ib.std() < I.std()
    hard = r.hard(I, grid)
    soft = r.soft(I, grid, 500.0)
    assert np.mean(np.abs(hard - soft) > 0.5) < 0.02
    assert r.level == pytest.approx(0.5 / 1.2)
    assert r.with_dose(2.0).dose == 2.0
    with pytest.raises(ValueError):
        ResistModel(threshold=0)
    with pytest.raises(ValueError):
        ResistModel(diffusion=-1)


# ----------------------------------------------------------------- metrology
def _bar(grid):
    return rasterize([Rect(-47.5 * NM, 52.5 * NM, -197.5 * NM, 202.5 * NM)], grid)


def test_edge_runs_rectangle_and_closed_lines(grid):
    runs = edge_runs(_bar(grid))
    assert len(runs) == 4
    assert {r.orient for r in runs} == {"v", "h"}
    assert sorted(r.length for r in runs) == [20, 20, 80, 80]
    full = rasterize([Rect(-47.5 * NM, 52.5 * NM, -642.5 * NM, 637.5 * NM)], grid)
    runs = edge_runs(full)
    assert len(runs) == 2 and all(r.closed for r in runs)


def test_epe_of_linear_latent_is_exact(grid):
    """V decreasing linearly across a vertical edge: the zero crossing is known."""
    T = _bar(grid)
    s = edge_samples(T, grid, corner_exclusion=60 * NM)
    s = s.subset(s.orient == 0)
    shift = 3.3 * NM
    X, _ = grid.mesh()
    x_right = 52.5 * NM
    V = -(X - (x_right + shift))  # positive left of x_right + shift
    e, miss = epe(V, grid, s.subset(s.normal > 0))
    np.testing.assert_allclose(e, shift, atol=1e-15)
    assert not miss.any()


def test_epe_missing_and_bridged(grid):
    T = _bar(grid)
    s = edge_samples(T, grid)
    e, miss = epe(-np.ones(grid.shape), grid, s, window=50 * NM)
    assert miss.all() and np.allclose(e, -50 * NM)
    e, miss = epe(np.ones(grid.shape), grid, s, window=50 * NM)
    assert miss.all() and np.allclose(e, 50 * NM)
    st = epe_stats(e, miss)
    assert st["epe_missing"] == len(s) and st["epe_max_nm"] == pytest.approx(50)


def test_edge_samples_respect_corner_exclusion(grid):
    s = edge_samples(_bar(grid), grid, step=5 * NM, corner_exclusion=40 * NM)
    v = s.subset(s.orient == 0)
    assert np.all(np.abs(v.along - 2.5 * NM) <= 200 * NM - 40 * NM + 1e-15)
    h = s.subset(s.orient == 1)
    # 100 nm line ends keep only their central 20 nm (4 sites at 5 nm spacing)
    assert len(h) == 8
    assert np.all(np.abs(h.along - 2.5 * NM) <= 10 * NM)
    one = edge_samples(_bar(grid), grid, step=5 * NM, corner_exclusion=60 * NM)
    assert len(one.subset(one.orient == 1)) == 2  # too short: one central site each


def test_measure_cd_tones(grid):
    X, _ = grid.mesh()
    I = 0.5 + 0.4 * np.cos(2 * np.pi * X / (grid.width / 5))
    cleared = measure_cd(I - 0.6, grid, CDSite("c", 0, 0, "x", 1))
    remaining = measure_cd(I - 0.6, grid, CDSite("r", grid.width / 10, 0, "x", 1, "remaining"))
    assert cleared["cd"] + remaining["cd"] == pytest.approx(grid.width / 5)
    assert measure_cd(-np.ones(grid.shape), grid, CDSite("m", 0, 0, "x", 1))["missing"]
    assert measure_cd(np.ones(grid.shape), grid, CDSite("b", 0, 0, "x", 1))["bridged"]


def test_measure_cd_all_crossings_on_one_side(grid):
    """Regression: a feature that fills most of the period, with the only opposite-tone
    sliver entirely to one side of the site, used to crash (empty max). The CD is the
    periodic span between the sliver's two edges, the long way round."""
    X, _ = grid.mesh()
    w = grid.width
    sliver = np.abs(X - 0.15 * w) < 0.02 * w  # 0.04 w wide, centred right of the site
    V = 0.5 - sliver.astype(float)  # +0.5 everywhere except the sliver
    r = measure_cd(V, grid, CDSite("wide", 0, 0, "x", 1), exact=False)
    assert not (r["missing"] or r["bridged"])
    assert r["cd"] == pytest.approx(0.96 * w, abs=2 * grid.dx)


def test_iou_topology_vertices(grid):
    T = _bar(grid)
    assert iou(T, T) == 1.0
    assert iou(np.zeros_like(T), np.zeros_like(T)) == 1.0
    assert topology(T, T)["ok"]
    assert topology(np.zeros_like(T), T)["missing"] == 1
    two = rasterize(
        [
            Rect(-147.5 * NM, -47.5 * NM, -97.5 * NM, 102.5 * NM),
            Rect(52.5 * NM, 152.5 * NM, -97.5 * NM, 102.5 * NM),
        ],
        grid,
    )
    bridged = rasterize([Rect(-147.5 * NM, 152.5 * NM, -97.5 * NM, 102.5 * NM)], grid)
    assert topology(bridged, two)["bridges"] == 1
    extra = two + rasterize([Rect(302.5 * NM, 352.5 * NM, 2.5 * NM, 52.5 * NM)], grid)
    assert topology(extra, two)["extra"] == 1
    assert vertex_count(T) == 4
    L = rasterize(
        [
            Rect(-47.5 * NM, 152.5 * NM, -47.5 * NM, 52.5 * NM),
            Rect(-47.5 * NM, 52.5 * NM, -47.5 * NM, 252.5 * NM),
        ],
        grid,
    )
    assert vertex_count(L) == 6


def test_mrc_detects_and_cleans(grid):
    thin = rasterize([Rect(-12.5 * NM, 17.5 * NM, -97.5 * NM, 102.5 * NM)], grid)  # 30 nm
    assert mrc(thin, grid, 40 * NM, 40 * NM)["width_violations"] == 1
    gap = rasterize(
        [
            Rect(-147.5 * NM, -12.5 * NM, -97.5 * NM, 102.5 * NM),
            Rect(17.5 * NM, 152.5 * NM, -97.5 * NM, 102.5 * NM),
        ],
        grid,
    )
    assert mrc(gap, grid, 40 * NM, 40 * NM)["space_violations"] == 1
    assert mrc(mrc_cleanup(gap, grid, 40 * NM, 40 * NM), grid, 40 * NM, 40 * NM)["violations"] == 0
    assert mrc(_bar(grid), grid, 40 * NM, 40 * NM)["violations"] == 0


def test_edge_samples_subset_keeps_fragment_column():
    s = EdgeSamples(
        np.zeros(3, int), np.zeros(3), np.zeros(3), np.ones(3, int), np.zeros(3, int), np.arange(3)
    )
    assert list(s.subset(np.array([True, False, True])).fragment) == [0, 2]


# ------------------------------------------------------------------ patterns
@pytest.mark.parametrize("family", P.FAMILIES)
def test_patterns_are_snapped_clean_and_deterministic(family, grid):
    for seed in range(3):
        p = P.make(family, seed)
        T = p.target(grid)
        assert set(np.unique(T)) <= {0.0, 1.0}, "edges must sit on pixel boundaries"
        assert mrc(T, grid, 40 * NM, 40 * NM)["violations"] == 0
        assert p.sites, "every pattern has at least one CD site"
        # features stay away from the tile edge (periodic images)
        ys, xs = np.nonzero(T)
        assert xs.min() > 20 and xs.max() < grid.nx - 20
        np.testing.assert_array_equal(T, P.make(family, seed).target(grid))
    assert P.make(family, 0).split == ("tuning" if family in P.TUNING_FAMILIES else "heldout")


def test_dataset_and_unknown_family():
    ds = P.dataset(2, seed=0)
    assert len(ds) == 2 * len(P.FAMILIES)
    assert len({p.name for p in ds}) == len(ds)
    with pytest.raises(ValueError):
        P.make("spirals")


def test_line_space_needs_integer_periods():
    with pytest.raises(ValueError):
        P.line_space(100, 200, Grid.square(256, 5e-9))
    p = P.line_space(100, 200, Grid(240, 256, 5e-9, 5e-9))
    assert p.sites[0].tone == "remaining"
