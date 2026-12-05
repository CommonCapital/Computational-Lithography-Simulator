"""Front-end tests with Streamlit's AppTest (runs the script headlessly)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def at():
    a = AppTest.from_file(APP, default_timeout=120)
    a.run()
    assert not a.exception
    return a


def _metric_table(at):
    df = at.dataframe[0].value
    return dict(zip(df["quantity"], df["value"], strict=False))


def test_default_line_space_prints_to_size(at):
    m = _metric_table(at)
    assert float(m["CD 'line' [nm]"]) == pytest.approx(100, abs=0.5)
    assert m["Topology OK"] == "True"
    assert not at.error


def test_defocus_reduces_nils(at):
    nils0 = float(_metric_table(at)["NILS 'line'"])
    at.slider(key="focus").set_value(200).run()
    assert float(_metric_table(at)["NILS 'line'"]) < nils0


def test_euv_wavelength_switch(at):
    at.selectbox(key="wl").select("EUV-like 13.5 nm").run()
    assert not at.exception and not at.error
    assert float(_metric_table(at)["CD 'line' [nm]"]) == pytest.approx(20, abs=0.5)


def test_invalid_space_shows_error(at):
    at.number_input(key="space").set_value(205).run()
    assert any("smaller than the pitch" in e.value for e in at.error)


def test_process_window_button(at):
    at.button(key="run_pw").click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert any("DOF" in lab for lab in labels)
    assert any("exposure latitude" in lab for lab in labels)


@pytest.mark.slow
def test_opc_ilt_on_contacts(at):
    at.selectbox(key="pattern").select("contacts").run()
    at.multiselect(key="methods").set_value(["baseline", "opc"]).run()
    at.slider(key="opc_it").set_value(6).run()
    at.button(key="run_opt").click().run()
    assert not at.exception and not at.error
    df = next(d.value for d in at.dataframe if "image evaluations" in d.value.columns)
    assert list(df["method"]) == ["baseline", "opc"]
    epe = dict(zip(df["method"], df["EPE rms [nm]"], strict=False))
    assert epe["opc"] < epe["baseline"]


def test_validation_tab(at):
    at.button(key="run_val").click().run()
    assert any("17/17" in s.value for s in at.success)
