"""OPC and ILT: fragments, gradients, convergence, budgets, mask rules, evaluation."""

import numpy as np
import pytest
from optics import Grid

from lithography import patterns as P
from lithography.evaluation import EvalSettings, Evaluator, dof_at_nominal
from lithography.geometry import Rect, rasterize
from lithography.ilt import (
    Corner,
    ILTConfig,
    default_corners,
    design_map,
    loss_and_grad,
    run_ilt,
    tv_and_grad,
)
from lithography.imaging import Imager
from lithography.metrics import edge_samples, epe, epe_stats, mrc
from lithography.opc import fragment_mask, make_fragments, run_opc
from lithography.pupil import Optics
from lithography.resist import ResistModel
from lithography.source import SourceShape, sample

NM = 1e-9


def _epe_rms(imager, resist, mask, target, grid):
    e, m = epe(resist.latent(imager.aerial(mask), grid), grid, edge_samples(target, grid))
    return epe_stats(e, m)["epe_rms_nm"]


# ---------------------------------------------------------------- fragments
def test_fragments_cover_edges_with_minimum_length(grid):
    T = P.make("elbows", 0).target(grid)
    fr = make_fragments(T, grid, fragment_length=40 * NM)
    assert np.all(fr.a1 - fr.a0 >= 40 * NM - 1e-15)
    perim = np.sum(fr.a1 - fr.a0)
    # Manhattan perimeter from the raster
    dv = np.sum(T != np.roll(T, 1, 1)) * grid.dy
    dh = np.sum(T != np.roll(T, 1, 0)) * grid.dx
    assert perim == pytest.approx(dv + dh)
    assert np.all(fr.lo <= 0) and np.all(fr.hi >= 0)


def test_fragment_mask_zero_bias_is_target_and_bias_moves_edges(grid):
    T = P.make("iso_trench", 0).target(grid)
    fr = make_fragments(T, grid)
    np.testing.assert_array_equal(fragment_mask(T, grid, fr, np.zeros(len(fr))), T)
    grown = fragment_mask(T, grid, fr, np.full(len(fr), 5 * NM))
    perim = np.sum(fr.a1 - fr.a0)
    added = (grown - T).sum() * grid.pixel_area
    assert added == pytest.approx(perim * 5 * NM, rel=1e-9)  # corners are not filled


def test_fragment_bias_limits_respect_mask_rules(grid):
    T = P.make("dense_trenches", 1).target(grid)
    fr = make_fragments(T, grid, min_width=40 * NM, min_space=40 * NM, max_bias=40 * NM)
    w = P.make("dense_trenches", 1).params["w"] * NM
    s = P.make("dense_trenches", 1).params["s"] * NM
    side = fr.orient == 0  # long trench sides: width w inside, space s outside
    assert np.min(fr.lo[side]) == pytest.approx(-(w - 40 * NM) / 2)
    assert np.min(fr.hi[side]) == pytest.approx(min(40 * NM, (s - 40 * NM) / 2))
    assert np.max(fr.hi) <= 40 * NM + 1e-15
    assert np.min(fr.lo[~side]) == pytest.approx(-40 * NM)  # line ends: limited by max_bias


# ----------------------------------------------------------------------- OPC
@pytest.mark.slow
def test_opc_reduces_epe_and_keeps_mask_rules(imager, resist, grid):
    for fam in ("iso_trench", "contacts"):
        T = P.make(fam, 1).target(grid)
        r = run_opc(imager, T, resist, iterations=20)
        before = _epe_rms(imager, resist, T, T, grid)
        after = _epe_rms(imager, resist, r.mask, T, grid)
        assert after < 0.35 * before, fam
        assert mrc(r.mask, grid, 40 * NM, 40 * NM)["violations"] == 0
        assert r.evaluations == r.history[-1]["evaluations"]
        losses = [h["loss"] for h in r.history]
        assert all(b <= a + 1e-30 for a, b in zip(losses, losses[1:], strict=False))


def test_opc_respects_evaluation_budget(imager, resist, grid):
    T = P.make("iso_trench", 0).target(grid)
    r = run_opc(imager, T, resist, iterations=50, max_evaluations=7)
    assert r.evaluations <= 7


# ----------------------------------------------------------------------- ILT
def test_tv_gradient_matches_fd(rng):
    m = rng.random((16, 16))
    tv, g = tv_and_grad(m, 1e-2)
    d = rng.standard_normal(m.shape)
    h = 1e-6
    fd = (tv_and_grad(m + h * d, 1e-2)[0] - tv_and_grad(m - h * d, 1e-2)[0]) / (2 * h)
    assert np.sum(g * d) == pytest.approx(fd, rel=1e-6)
    assert tv_and_grad(np.ones((8, 8)), 1e-2)[0] == pytest.approx(1e-2)


def test_design_map_identity_and_range(rng):
    g = Grid.square(32, 10e-9)
    im = Imager(g, Optics(), sample(SourceShape("disk", 0.5), 0.2))
    th = rng.random(g.shape)
    m, vjp = design_map(th, im, 0.0, 0.0)
    assert m is th
    G = rng.standard_normal(g.shape)
    assert vjp(G) is G
    m, _ = design_map(th, im, 12e-9, 20.0)
    assert m.min() >= 0 and m.max() <= 1


def test_full_ilt_gradient_matches_finite_differences(rng):
    g = Grid.square(32, 10e-9)
    im = Imager(g, Optics(), sample(SourceShape("disk", 0.5), 0.2))
    R = ResistModel(0.5, 1.7, diffusion=6e-9)
    T = rasterize([Rect.centered(0, 0, 100e-9, 160e-9)], g)
    cfg = ILTConfig(corners=default_corners(), tv_weight=0.004, bin_weight=0.05, filter_sigma=10e-9)
    th = np.clip(T * 0.7 + 0.15 + 0.05 * rng.standard_normal(T.shape), 0, 1)

    def obj(t):
        m, vjp = design_map(t, im, cfg.filter_sigma, 8.0)
        L, gm, _ = loss_and_grad(m, T, im, R, cfg, 25.0)
        return L, vjp(gm)

    L, G = obj(th)
    h = 1e-6
    for _ in range(5):
        d = rng.standard_normal(th.shape)
        fd = (obj(th + h * d)[0] - obj(th - h * d)[0]) / (2 * h)
        assert np.sum(G * d) == pytest.approx(fd, rel=1e-5)


def test_torch_autograd_parity(rng):
    pytest.importorskip("torch")
    from lithography.torch_model import torch_loss_and_grad

    g = Grid.square(32, 10e-9)
    im = Imager(
        g, Optics(zernike={9: 0.02}), sample(SourceShape("annulus", 0.8, sigma_in=0.5), 0.2)
    )
    R = ResistModel(0.5, 1.6, diffusion=5e-9)
    T = rasterize([Rect.centered(0, 0, 120e-9, 120e-9)], g)
    cfg = ILTConfig(corners=default_corners(), tv_weight=0.003, bin_weight=0.05)
    th = np.clip(T + 0.1 * rng.standard_normal(T.shape), 0, 1)
    m, vjp = design_map(th, im, cfg.filter_sigma, 10.0)
    L, gm, _ = loss_and_grad(m, T, im, R, cfg, 30.0)
    Lt, Gt = torch_loss_and_grad(th, T, im, R, cfg, 30.0, 10.0)
    assert L == pytest.approx(Lt, rel=1e-12)
    np.testing.assert_allclose(vjp(gm), Gt, atol=1e-12 * np.abs(Gt).max())


@pytest.mark.slow
def test_ilt_improves_printing_and_counts_evaluations(imager, resist, grid):
    T = P.make("contacts", 1).target(grid)
    cfg = ILTConfig(iterations=60, corners=[Corner(), Corner(50e-9, 1.0, 1.0)])
    r = run_ilt(imager, T, resist, cfg)
    assert r.evaluations == 60 * 2 * 2  # two foci, forward + adjoint each
    assert r.history[-1]["loss"] < 0.5 * r.history[0]["loss"]
    assert set(np.unique(r.mask_binary)) <= {0.0, 1.0}
    assert _epe_rms(imager, resist, r.mask_binary, T, grid) < 0.5 * _epe_rms(
        imager, resist, T, T, grid
    )
    assert r.mrc_after["violations"] <= r.mrc_before_cleanup["violations"]


def test_ilt_budget_cap(imager, resist, grid):
    T = P.make("iso_trench", 0).target(grid)
    r = run_ilt(imager, T, resist, ILTConfig(iterations=100, max_evaluations=21))
    assert r.evaluations <= 21 and len(r.history) == 10


# ---------------------------------------------------------------- evaluation
def test_dof_at_nominal():
    f = np.array([-2, -1, 0, 1, 2.0])
    assert dof_at_nominal(f, np.array([0, 1, 1, 1, 0], bool)) == 2.0
    assert dof_at_nominal(f, np.array([1, 1, 0, 1, 1], bool)) == 0.0


def test_evaluator_fine_grid_matches_coarse_for_pixel_masks(grid, src, resist):
    p = P.make("contacts", 2)
    fast = EvalSettings(factor=1, focus=np.array([0.0, 60e-9]), dose=np.array([1.0]))
    fine = EvalSettings(factor=3, focus=np.array([0.0, 60e-9]), dose=np.array([1.0]))
    a = Evaluator(grid, Optics(), src, resist, fast)
    b = Evaluator(grid, Optics(), src, resist, fine)
    ma = a.evaluate(p.target(a.grid), p.target(a.grid), p.sites)
    mb = b.evaluate(p.target(b.grid), p.target(b.grid), p.sites)
    # identical images; only the EPE site sampling differs between grids
    assert ma["cd_err_max_nm"] == pytest.approx(mb["cd_err_max_nm"], abs=1e-6)
    assert ma["iou"] == pytest.approx(mb["iou"], abs=0.02)
    for k in ("pw_pass_fraction", "pw_pass_epe5", "pw_pass_epe10", "pvband_nm", "vertices"):
        assert k in mb
