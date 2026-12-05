"""CLI, configuration, provenance and file outputs."""

import json

import h5py
import numpy as np
import pytest

from lithography.cli import main
from lithography.io import load_config, load_h5, run_metadata, save_csv, save_h5
from lithography.model import build

SMALL_LS = """
name: tiny_ls
grid: {nx: 120, ny: 32, pixel: 5e-9}
optics: {wavelength: 193e-9, NA: 0.85}
source: {kind: disk, sigma: 0.5, step: 0.2}
resist: {threshold: 0.5, dose: anchor}
pattern: {type: line_space, space_nm: 100, pitch_nm: 200}
sweep: {focus_nm: [-100, 100, 5], dose: [0.95, 1.05, 3], focus_fine_nm: [-100, 100, 9]}
"""

SMALL_OPT = """
name: tiny_opt
grid: {nx: 256, ny: 256, pixel: 5e-9}
optics: {wavelength: 193e-9, NA: 0.85}
source: {kind: disk, sigma: 0.5, step: 0.2}
imaging: {kernel_tol: 5e-2}
resist: {threshold: 0.5, dose: anchor}
anchor: {pattern: {type: anchor_trenches}}
pattern: {type: family, family: contacts, seed: 2}
methods: [baseline, opc, ilt]
opc: {iterations: 4}
ilt: {iterations: 6, corners: {focus: 50e-9, dose: 0.05}}
evaluation: {factor: 1, focus_nm: [-60, 60, 3], dose: [0.95, 1.05, 3]}
"""


def _write(tmp_path, text, name="cfg.yaml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_load_config_coerces_scientific_notation(tmp_path):
    cfg = load_config(_write(tmp_path, SMALL_LS))
    assert cfg["optics"]["wavelength"] == pytest.approx(193e-9)
    assert isinstance(cfg["grid"]["pixel"], float)


def test_build_anchors_dose_and_custom_rects(tmp_path):
    S = build(load_config(_write(tmp_path, SMALL_LS)))
    assert 1.4 < S.resist.dose < 1.9
    cfg = {
        "pattern": {
            "type": "rects",
            "rects_nm": [[-47.5, 52.5, -197.5, 202.5]],
            "sites": [{"name": "w", "cx_nm": 2.5, "cy_nm": 2.5, "target_nm": 100}],
        },
        "resist": {"dose": 1.7},
    }
    S = build(cfg)
    assert S.target.sum() == 20 * 80 and S.resist.dose == 1.7
    with pytest.raises(ValueError):
        build({"pattern": {"type": "spiral"}})
    with pytest.raises(ValueError):
        build({"pattern": {"type": "rects", "rects_nm": [[-50, 50, -50, 50]]}})


def test_simulate_cli_writes_outputs(tmp_path, capsys):
    cfg = _write(tmp_path, SMALL_LS)
    out = tmp_path / "sim"
    assert main(["simulate", "--config", str(cfg), "--out", str(out)]) == 0
    for f in (
        "fields.h5",
        "metrics.csv",
        "fem.csv",
        "process_window.csv",
        "el_dof.csv",
        "run.json",
        "summary.png",
        "process_window.png",
        "source.png",
        "profile.png",
    ):
        assert (out / f).exists(), f
    summary = json.loads((out / "run.json").read_text())["summary"]
    assert summary["sites"][0]["cd_nm"] == pytest.approx(100.0, abs=1e-6)
    fields = load_h5(out / "fields.h5")
    assert fields["focus_stack"].shape == (5, 32, 120)
    assert "dose_nominal" in fields["attrs"]
    assert '"k1"' in capsys.readouterr().out


def test_optimize_cli_writes_outputs(tmp_path):
    cfg = _write(tmp_path, SMALL_OPT)
    out = tmp_path / "opt"
    assert main(["optimize", "--config", str(cfg), "--out", str(out), "--no-plots"]) == 0
    md = json.loads((out / "run.json").read_text())
    assert set(md["summary"]["methods"]) == {"baseline", "opc", "ilt"}
    assert md["metadata"]["config"]["name"] == "tiny_opt"
    with h5py.File(out / "masks.h5") as f:
        assert {"target", "mask_opc", "mask_ilt", "mask_ilt_continuous"} <= set(f)
    assert (out / "history_opc.csv").exists() and (out / "history_ilt.csv").exists()


def test_validate_and_info(capsys):
    assert main(["validate"]) == 0
    out = capsys.readouterr().out
    assert "17/17" in out
    assert main(["info"]) == 0
    assert "optics-diffraction" in capsys.readouterr().out


def test_metadata_and_io_roundtrip(tmp_path):
    md = run_metadata({"a": 1}, seed=3)
    assert md["seed"] == 3 and md["config"] == {"a": 1}
    assert "numpy" in md["versions"] and "cpu_count" in md["hardware"]
    save_h5(tmp_path / "x.h5", {"a": np.arange(4)}, {"k": 1.5, "d": {"x": 1}})
    d = load_h5(tmp_path / "x.h5")
    assert list(d["a"]) == [0, 1, 2, 3] and d["attrs"]["k"] == 1.5
    save_csv(tmp_path / "r.csv", [{"a": 1, "_hidden": 2}, {"b": 3}])
    assert (tmp_path / "r.csv").read_text().splitlines()[0] == "a,b"


def test_cli_requires_subcommand():
    with pytest.raises(SystemExit):
        main([])
