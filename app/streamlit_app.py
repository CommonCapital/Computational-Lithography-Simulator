"""Computational lithography explorer (Streamlit front end).

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lithography import explorer as E  # noqa: E402
from lithography import patterns as P  # noqa: E402
from lithography import plotting as pl  # noqa: E402
from lithography.source import SHAPES  # noqa: E402

NM = 1e-9
RESULTS = ROOT / "results"

st.set_page_config(page_title="Lithography explorer", page_icon="🔬", layout="wide")


def fig_out(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# ================================================================ sidebar
sb = st.sidebar
sb.title("🔬 Lithography explorer")
sb.caption("Scalar partially coherent imaging · threshold resist · OPC · ILT")

sb.subheader("Projection optics")


def _wavelength_preset():
    """Reset NA, pixel and line/space to sensible values for the new wavelength."""
    euv = E.WAVELENGTHS[st.session_state["wl"]] < 50e-9
    st.session_state.update(
        na=0.33 if euv else 0.85,
        pixel=1.0 if euv else 5.0,
        pitch=40 if euv else 200,
        space=20 if euv else 100,
    )


for _k, _v in {"na": 0.85, "pixel": 5.0, "pitch": 200, "space": 100}.items():
    st.session_state.setdefault(_k, _v)
wl_name = sb.selectbox("Wavelength", list(E.WAVELENGTHS), key="wl", on_change=_wavelength_preset)
wl = E.WAVELENGTHS[wl_name]
NA = sb.slider("Numerical aperture NA", 0.2, 0.95, step=0.01, key="na")
focus_nm = sb.slider("Defocus [nm]", -300, 300, 0, 5, key="focus")
with sb.expander("Aberrations (waves RMS)"):
    z9 = st.slider("Spherical Z9", -0.10, 0.10, 0.0, 0.005, key="z9")
    z8 = st.slider("Coma Z8 (x)", -0.10, 0.10, 0.0, 0.005, key="z8")

sb.subheader("Illumination")
src_kind = sb.selectbox("Source shape", SHAPES, index=SHAPES.index("disk"), key="src")
sigma = sb.slider(
    "sigma (outer)",
    0.1,
    1.0,
    0.5,
    0.05,
    key="sigma",
    disabled=src_kind in ("coherent", "dipole", "quadrupole"),
)
sigma_in = sb.slider(
    "sigma (inner)",
    0.0,
    0.95,
    0.5,
    0.05,
    key="sigma_in",
    disabled=src_kind not in ("annulus", "quasar"),
)
pole_c = sb.slider(
    "pole centre",
    0.2,
    0.9,
    0.6,
    0.05,
    key="pole_c",
    disabled=src_kind not in ("dipole", "quadrupole"),
)
pole_r = sb.slider(
    "pole radius",
    0.05,
    0.4,
    0.2,
    0.05,
    key="pole_r",
    disabled=src_kind not in ("dipole", "quadrupole"),
)
step = sb.select_slider("Source sampling step", [0.2, 0.1, 0.05], 0.1, key="step")

sb.subheader("Pattern (cleared = white)")
pattern = sb.selectbox("Pattern", E.PATTERNS, key="pattern")
pixel_nm = 5.0
space_nm, pitch_nm, seed, upload = 100, 200, 0, None
if pattern == "line/space":
    pixel_nm = sb.selectbox("Pixel [nm]", [5.0, 1.0], key="pixel")
    pitch_nm = int(sb.number_input("Pitch [nm]", 10, 1200, step=10, key="pitch"))
    space_nm = int(sb.number_input("Space (cleared) [nm]", 5, 1195, step=5, key="space"))
elif pattern == "upload":
    up = sb.file_uploader(
        "Target image (PNG/JPG, mapped onto 1.28 um)", ["png", "jpg", "jpeg"], key="upload"
    )
    if up is not None:
        from PIL import Image

        upload = np.asarray(Image.open(up).convert("L"))
else:
    seed = int(sb.number_input("Random seed", 0, 999, 0, key="seed"))

sb.subheader("Resist")
dose_mode = sb.radio(
    "Dose",
    ["anchor", "manual"],
    horizontal=True,
    key="dose_mode",
    help="anchor = dose-to-size of the reference feature at best focus",
)
dose = sb.number_input(
    "Manual dose (relative to Eth)", 0.1, 5.0, 1.7, 0.05, key="dose", disabled=dose_mode == "anchor"
)
threshold = sb.slider("Clearing threshold Eth", 0.1, 0.9, 0.5, 0.05, key="thr")
diffusion = sb.slider("Acid diffusion length [nm]", 0, 30, 0, 1, key="diff")

params = E.Params(
    wavelength=wl,
    NA=NA,
    source=src_kind,
    sigma=sigma,
    sigma_in=min(sigma_in, sigma - 0.05),
    pole_center=pole_c,
    pole_radius=pole_r,
    source_step=step,
    focus=focus_nm * NM,
    z9_spherical=z9,
    z8_coma=z8,
    pixel=pixel_nm * NM,
    pattern=pattern,
    seed=seed,
    space_nm=space_nm,
    pitch_nm=pitch_nm,
    upload=upload,
    threshold=threshold,
    dose_mode=dose_mode,
    dose=dose,
    diffusion=diffusion * NM,
)
errors = E.validate_params(params)

# ================================================================== tabs
st.title("Computational lithography")
st.caption(
    "Abbe / Hopkins (SOCS) partially coherent imaging, threshold resist, contour "
    "metrology, process windows, edge-based OPC and adjoint ILT."
)
tabs = st.tabs(
    ["🖼️ Imaging", "📈 Process window", "🛠️ OPC / ILT", "📊 Benchmark", "✅ Validation", "📚 Theory"]
)

# ---------------------------------------------------------------- imaging
with tabs[0]:
    if errors:
        for e in errors:
            st.error(e)
    else:
        try:
            r = E.simulate_image(params)
        except ValueError as e:
            st.error(str(e))
            r = None
        if r is not None:
            S, g = r.setup, r.setup.grid
            half = min(g.width, g.height) / 2
            c1, c2, c3 = st.columns(3)
            with c1:
                fig, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
                pl.plot_raster(ax, r.target, g, "Mask = target (cleared white)", half=half)
                fig_out(fig)
            with c2:
                fig, ax = plt.subplots(figsize=(4.6, 4), constrained_layout=True)
                im = pl.plot_aerial(
                    ax,
                    r.aerial,
                    g,
                    r.target,
                    r.latent,
                    "Aerial image · printed (green) · target (cyan)",
                    half=half,
                )
                fig.colorbar(im, ax=ax, shrink=0.8, label="I / I_clear")
                fig_out(fig)
            with c3:
                fig, ax = plt.subplots(figsize=(4, 4), constrained_layout=True)
                pl.plot_source(ax, S.shape, S.source)
                fig_out(fig)
            c4, c5 = st.columns([3, 2])
            with c4:
                row = g.ny // 2
                fig, ax = plt.subplots(figsize=(7, 3), constrained_layout=True)
                pl.plot_profile(ax, g.x, r.aerial[row], level=S.resist.level)
                ax.fill_between(
                    g.x / NM,
                    0,
                    r.target[row] * r.aerial.max(),
                    color="#00a0b0",
                    alpha=0.12,
                    label="target cleared",
                )
                ax.legend(fontsize=7)
                ax.set_title("Horizontal cut line through the centre")
                fig_out(fig)
            with c5:
                site = S.pattern.sites[0].name if S.pattern.sites else None
                k1 = r.metrics.get("k1 (half-pitch)")
                t1, t2, t3 = st.columns(3)
                if site is not None:
                    t1.metric(f"CD '{site}' [nm]", f"{r.metrics[f'CD {site!r} [nm]']:.1f}")
                    t2.metric("NILS", f"{r.metrics[f'NILS {site!r}']:.2f}")
                if "EPE rms [nm]" in r.metrics:
                    t3.metric("EPE rms [nm]", f"{r.metrics['EPE rms [nm]']:.1f}")
                elif k1 is not None:
                    t3.metric("k1", f"{k1:.3f}")
                st.markdown("**Measured**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "quantity": k,
                                "value": (f"{v:.4g}" if isinstance(v, float) else str(v)),
                            }
                            for k, v in r.metrics.items()
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
                st.caption(f"computed in {r.seconds * 1e3:.0f} ms")
                st.download_button(
                    "Download cut line (CSV)", E.image_csv(r), "cutline.csv", key="dl_cut"
                )
            if params.dose_mode == "anchor" and not r.metrics["Topology OK"]:
                st.info(
                    "The printed pattern differs from the target in topology "
                    "(missing or merged features): try OPC/ILT or a different dose."
                )

# --------------------------------------------------------- process window
with tabs[1]:
    st.markdown(
        "Focus-exposure matrix at the pattern's first CD site. Dose is relative to "
        "the nominal (anchored) dose; spec = CD within ±10 %."
    )
    c1, c2 = st.columns(2)
    frange = c1.slider("Focus range ± [nm]", 50, 400, 150, 25, key="pw_f")
    drange = c2.slider("Dose range ± [%]", 2, 20, 10, 1, key="pw_d")
    if st.button("Run process window", type="primary", key="run_pw", disabled=bool(errors)):
        try:
            with st.spinner("Sweeping focus and dose ..."):
                st.session_state["pw"] = E.process_window(params, frange * NM, 13, drange / 100)
        except ValueError as e:
            st.error(str(e))
    pw = st.session_state.get("pw")
    if pw is not None:
        cols = st.columns(len(pw.dof) + 1)
        for c, (k, v) in zip(cols, pw.dof.items(), strict=False):
            c.metric(k, f"{v:.0f}")
        cols[-1].metric("Max exposure latitude [%]", f"{np.nanmax(pw.d_hi - pw.d_lo) * 100:.1f}")
        fig, axs = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        nd = len(pw.dose)
        pl.plot_bossung(
            axs[0], pw.focus, pw.dose, pw.cd, pw.target, doses_to_show=list(range(0, nd, 2))
        )
        err = (pw.cd - pw.target) / pw.target * 100
        pl.plot_fem(
            axs[1],
            pw.focus,
            pw.dose,
            err,
            "CD error [%]",
            "%",
            vmin=-30,
            vmax=30,
            pass_map=np.abs(err) <= 10,
        )
        pl.plot_el_dof(axs[2], pw.frontier)
        fig_out(fig)
        st.caption(f"{pw.seconds:.1f} s")

# ---------------------------------------------------------------- OPC/ILT
with tabs[2]:
    if pattern not in P.FAMILIES:
        st.info(
            "Choose one of the procedural 2D pattern families in the sidebar "
            "(e.g. *contacts*, *line_ends*, *elbows*) to run mask correction."
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        methods = c1.multiselect(
            "Methods", ["baseline", "opc", "ilt"], ["baseline", "opc", "ilt"], key="methods"
        )
        opc_it = c2.slider("OPC iterations", 2, 40, 20, key="opc_it")
        ilt_it = c3.slider("ILT iterations", 10, 200, 100, 10, key="ilt_it")
        multi = c4.checkbox("ILT over focus/dose corners", True, key="multi")
        if st.button(
            "Optimise mask", type="primary", key="run_opt", disabled=bool(errors) or not methods
        ):
            bar = st.progress(0.0, "starting")
            done = []

            def prog(name):
                done.append(name)
                bar.progress(len(done) / len(methods), f"running {name}")

            try:
                st.session_state["opt"] = E.optimize(
                    params, methods, opc_it, ilt_it, multi, progress=prog
                )
            except ValueError as e:
                st.error(str(e))
            bar.empty()
        o = st.session_state.get("opt")
        if o is not None:
            st.dataframe(
                pd.DataFrame(E.metrics_table(o.results)).round(3), hide_index=True, width="stretch"
            )
            from lithography.optimize import comparison_figure, convergence_figure

            p = ROOT / ".streamlit_tmp"
            p.mkdir(exist_ok=True)
            comparison_figure(o.setup, o.results, p / "cmp.png")
            st.image(
                str(p / "cmp.png"),
                caption="Mask · aerial image with printed (green) and "
                "target (cyan) contours · focus-exposure map of max |EPE| (black: CD pass)",
            )
            if any(r.history for r in o.results.values()):
                convergence_figure(o.results, p / "conv.png")
                st.image(str(p / "conv.png"))
            st.download_button("Download masks (NPZ)", E.masks_npz(o), "masks.npz", key="dl_m")
            st.caption(
                f"total {o.seconds:.1f} s · evaluation on the optimisation grid over "
                "7 foci × 5 doses (the benchmark uses a 3× finer grid, 13 × 11)"
            )

# -------------------------------------------------------------- benchmark
with tabs[3]:
    summ = RESULTS / "benchmark" / "summary.json"
    if not summ.exists():
        st.info("Run `python experiments/benchmark.py` to generate the benchmark results.")
    else:
        s = json.loads(summ.read_text())
        st.markdown(
            f"**{s['n_patterns']} held-out patterns** from 5 unseen families; "
            f"hyper-parameters chosen on the tuning families: `{s['chosen']}`."
        )
        rows = []
        for m, v in s["methods"].items():
            med, lo, hi = v["median_epe_improvement"]
            rows.append(
                {
                    "method": m,
                    "median EPE rms [nm]": v["median_epe_rms_nm"],
                    "median EPE improvement": f"{med:.0%} [{lo:.0%}, {hi:.0%}]",
                    "mean PW pass (CD ±10 %)": v["mean_pw_pass_fraction"],
                    "mean PW pass (EPE 10 nm)": v["mean_pw_pass_epe10"],
                    "median PV band [nm]": v["median_pvband_nm"],
                    "MRC violations": v["mrc_violations_total"],
                    "median vertices": v["median_vertices"],
                    "median evaluations": v["median_evaluations"],
                }
            )
        st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
        st.markdown("**Paired differences** (median or mean with bootstrap 95 % CI)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "comparison": k,
                        **{m: f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for m, (a, b, c) in v.items()},
                    }
                    for k, v in s["paired"].items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        for f in ("benchmark_bars.png", "benchmark_scatter.png", "ablations.png"):
            if (RESULTS / "benchmark" / f).exists():
                st.image(str(RESULTS / "benchmark" / f))
        ex = sorted((RESULTS / "benchmark" / "examples").glob("*.png"))
        if ex:
            pick = st.selectbox("Example pattern", [e.stem for e in ex], key="bench_ex")
            st.image(str(RESULTS / "benchmark" / "examples" / f"{pick}.png"))

# ------------------------------------------------------------- validation
with tabs[4]:
    st.markdown(
        "Every check compares the code with a closed-form result or an exact "
        "identity (17 checks, ~5 s)."
    )
    if st.button("Run validation suite", type="primary", key="run_val"):
        from lithography.validation import run_validation

        bar = st.progress(0.0)
        rows = run_validation(lambda i, n, t: bar.progress(i / n, t))
        bar.empty()
        st.session_state["val"] = rows
    rows = st.session_state.get("val")
    if rows:
        n_ok = sum(r["passed"] is not False for r in rows)
        (st.success if n_ok == len(rows) else st.error)(f"{n_ok}/{len(rows)} checks passed")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "check": r["check"],
                        "measured": "skipped" if r["measured"] is None else f"{r['measured']:.2e}",
                        "tolerance": f"{r['tolerance']:.0e}",
                        "pass": "—" if r["passed"] is None else ("✅" if r["passed"] else "❌"),
                        "what": r["detail"],
                    }
                    for r in rows
                ]
            ),
            hide_index=True,
            width="stretch",
        )

# ----------------------------------------------------------------- theory
with tabs[5]:
    st.markdown(r"""
**Abbe imaging.** Each incoherent source point $s$ (weight $w_s$) tilts the illumination:
$$A_s=\mathcal F^{-1}\!\left[P(\mathbf f+\mathbf s)\,S(\mathbf f)\,\mathcal F(M)\right],\qquad
I=\frac{\sum_s w_s|A_s|^2}{I_\text{clear}}$$
with the pupil $P=\operatorname{circ}(\lambda|\mathbf f|/\text{NA})\,e^{-i\pi\lambda\Delta z|\mathbf f|^2}
e^{i2\pi\sum_j c_jZ_j}$ and the pixel factor $S=\operatorname{sinc}(f_x\Delta x)\operatorname{sinc}(f_y\Delta y)$.

**Hopkins / SOCS.** With $Q_{s,\mathbf f}=\sqrt{w_s}P(\mathbf f+\mathbf s)$ and the SVD $Q=U\Sigma V^H$:
$$I=\sum_k \sigma_k^2\left|\mathcal F^{-1}[V^H_k S\,\mathcal F(M)]\right|^2/I_\text{clear}$$
— exact with all kernels, optimal when truncated.

**Resist.** Latent image $L=D\,(G_\sigma*I)-E_\text{th}$; printed (cleared) where $L\ge0$;
smooth model $C_\beta=\operatorname{sigmoid}(\beta L)$.

**Metrology.** $\text{NILS}=\text{CD}\cdot|\partial_x I|/I$ at the edge; EPE = signed distance from
target edge to printed contour along the outward normal.

**ILT.** $m=\operatorname{sigmoid}(\kappa(G_r*\theta-\tfrac12))$,
$$\mathcal L=\sum_c w_c\,\overline{(C_{\beta,c}-T)^2}+\alpha\,\mathrm{TV}(m)+\gamma\,\overline{m(1-m)},$$
gradient by the adjoint $\partial\mathcal L/\partial M=2\,\mathrm{Re}\,\mathcal F^{-1}
[S\sum_k\lambda_k\bar H_k\,\mathcal F(G\,A_k)]$, $G=\partial\mathcal L/\partial I$.

**Rayleigh.** $\text{CD}=k_1\lambda/\text{NA}$, $\text{DOF}=k_2\lambda/\text{NA}^2$ — $k_1,k_2$ are
process-dependent. The EUV-like setting is a scalar thin-mask approximation only.
""")
