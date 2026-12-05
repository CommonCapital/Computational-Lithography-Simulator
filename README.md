<div align="center">

# 🔬 Computational Lithography Simulator

**Partially coherent imaging (Abbe and Hopkins/SOCS) · threshold resist · CD, NILS and
edge-placement metrology · focus-exposure process windows · edge-based OPC ·
adjoint-gradient inverse lithography (ILT) · interactive Streamlit front end**

[![CI](https://github.com/CommonCapital/Computational-Lithography-Simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/CommonCapital/Computational-Lithography-Simulator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-102%20%2B%208%20browser-brightgreen)
![Validation](https://img.shields.io/badge/validation-17%2F17-brightgreen)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

<img src="docs/images/hero.png" alt="Target layout, uncorrected print, edge-based OPC and inverse lithography on a held-out random layout" width="100%">

<img src="docs/images/ilt_evolution.gif" alt="Animation: inverse lithography growing assist features while the printed contour converges to the target" width="62%">

</div>

---

## Contents

1. [What it is](#what-it-is)
2. [Results at a glance](#results-at-a-glance)
3. [Quick start](#quick-start)
4. [The front end](#the-front-end)
5. [Physics and mathematics](#physics-and-mathematics)
6. [Validation](#validation)
7. [Results](#results)
8. [Architecture](#architecture)
9. [Testing](#testing)
10. [Reproducing everything](#reproducing-everything)
11. [Limitations](#limitations)
12. [Citing, contributing, license](#citing-contributing-license)

---

## What it is

A chip pattern is printed by projecting a **mask** through a lens onto photoresist. When the
features are smaller than the wavelength (100 nm lines with 193 nm light), the lens passes only a
few diffraction orders: corners round, line ends pull back, and small contacts fail to print.
**Computational lithography** predicts that image and then *pre-distorts the mask* so the
printed result matches the design.

It is part of a semiconductor-engineering portfolio and reuses the
[Optical Diffraction Simulator](https://github.com/CommonCapital/Optical-Diffraction-Simulator)
(sampling grid, Zernike polynomials, angular-spectrum propagator). The companion
[FDTD Electromagnetic Solver](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver) is the rigorous tool for the 3D mask
effects this thin-mask model leaves out. It provides:

| Stage | What the code does |
|---|---|
| **Illumination** | coherent, disk, annulus, dipole, quadrupole and quasar sources, sampled with area weights and inversion symmetry |
| **Imaging** | Abbe sum over source points and the Hopkins transmission cross-coefficient factored into SOCS kernels; defocus (paraxial or exact) and Zernike aberrations; pixel-aperture correction so images do not depend on the grid |
| **Resist** | constant-threshold and sigmoid models with Gaussian acid diffusion; dose-to-size anchoring |
| **Metrology** | CD by band-limited interpolation, NILS, edge-placement error (EPE) along edge normals, IoU, missing/bridged features, mask vertex count, Manhattan mask-rule check (MRC) |
| **Process window** | focus-exposure matrices, Bossung curves, exposure latitude vs depth of focus, EPE sweeps, PV bands |
| **OPC** | edge fragmentation, MEEF-scaled per-fragment bias updates, step rejection, mask-rule bias limits |
| **ILT** | filter-and-project mask parametrisation, smooth resist, multi-corner (focus × dose) loss, hand-written adjoint gradient, Adam, MRC clean-up |
| **Evidence** | 17 analytic checks, a held-out OPC-vs-ILT benchmark with bootstrap intervals, ablations, imaging studies |
| **Interfaces** | Python API, `lithography` CLI with YAML configs, Streamlit explorer, Jupyter walkthrough |

Everything is NumPy/SciPy. PyTorch is optional: it only cross-checks the ILT gradient.

## Results at a glance

**The manual's reference experiment** (193 nm, NA 0.85, disk σ = 0.5, 100 nm lines and spaces,
k₁ = 0.44):

| Quantity | Value |
|---|---|
| Aerial image max / min (clear field = 1) | 0.488 / 0.126 (contrast 0.59) |
| Dose-to-size (threshold 0.5) | 1.634 × E<sub>th</sub> (clearing level I = 0.306) |
| CD at best focus / NILS | 100.00 nm / 1.86 |
| CD at ±150 nm defocus (nominal dose) | 100.20 nm |
| Depth of focus at 5 % / 8 % / 10 % exposure latitude | **360 / 310 / 270 nm** |
| Maximum exposure latitude (best focus) | 18.7 % |

**Mask correction on 20 held-out layouts** from five families never used for tuning,
scored on a 3× finer grid over 13 foci × 11 doses:

| Method | Median EPE rms | PW pass fraction (CD ±10 %) | Median PV band | MRC violations (total) | Median vertices | Image evaluations |
|---|---|---|---|---|---|---|
| No correction | 12.86 nm | 0.19 | 5.12 nm | 0 | 8 | 0 |
| **Edge-based OPC** | 2.98 nm | **0.59** | 5.81 nm | 6 | 91 | 34 |
| ILT, nominal focus | **2.67 nm** | 0.54 | 6.38 nm | 43 | 306 | 300 |
| ILT, OPC's budget | 6.11 nm | 0.34 | 5.24 nm | 1 | 136 | 33 |
| ILT, focus/dose corners | 3.23 nm | 0.56 | 6.34 nm | 44 | 300 | 600 |

> **The honest summary.** Both correction methods cut the edge-placement error by about 80 %
> (OPC 78 % [75, 82], ILT 80–82 %, bootstrap 95 % intervals). **At this pitch and with this
> resist model, ILT did not beat a well-tuned edge OPC.** Its EPE is not significantly lower
> (ILT-nominal minus OPC = −0.26 nm [−0.94, +0.13]), its process-window pass fraction is lower
> (−0.048 [−0.095, −0.007]), and it needs 9–18× more image evaluations, 3× more vertices and
> leaves 7× more mask-rule violations. With the same evaluation budget as OPC, ILT is much
> worse. Optimising over focus/dose corners narrowed the PV band compared with nominal-only ILT
> (−0.19 nm [−0.24, −0.10]) but did not raise the pass fraction significantly.

**Validation:** 17/17 analytic checks pass, 13 of them at round-off (~10⁻¹⁵). The ILT gradient
matches finite differences to 2 × 10⁻⁹ and PyTorch autograd to 7 × 10⁻¹⁶.

## Quick start

```bash
git clone https://github.com/CommonCapital/Computational-Lithography-Simulator.git
cd Computational-Lithography-Simulator
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # or: pip install -e ".[app]" for the front end only
```

```bash
lithography validate                                   # 17 analytic checks (~5 s)
lithography simulate --config configs/duv.yaml         # reference experiment -> results/duv/
lithography optimize --config configs/opc.yaml         # OPC on an elbow -> results/opc_elbow/
streamlit run app/streamlit_app.py                     # interactive explorer
```

From Python:

```python
from lithography.model import build
from lithography.opc import run_opc
from lithography.metrics import edge_samples, epe, epe_stats

S = build(
    {
        "grid": {"nx": 256, "ny": 256, "pixel": 5e-9},
        "optics": {"wavelength": 193e-9, "NA": 0.85},
        "source": {"kind": "disk", "sigma": 0.5, "step": 0.1},
        "resist": {"threshold": 0.5, "dose": "anchor"},
        "anchor": {"pattern": {"type": "anchor_trenches"}},
        "pattern": {"type": "family", "family": "elbows", "seed": 1},
    }
)
T = S.target
I = S.imager.aerial(T, focus=0.0)  # I / I_clear
V = S.resist.latent(I, S.grid)  # >= 0 where the resist clears
print(epe_stats(*epe(V, S.grid, edge_samples(T, S.grid))))

mask = run_opc(S.imager, T, S.resist, iterations=20).mask
```

## The front end

`streamlit run app/streamlit_app.py` opens a six-tab explorer. Every control is in the sidebar:
wavelength (193, 248, 365 nm or EUV-like 13.5 nm), NA, defocus, spherical and coma aberrations,
source shape and σ, pattern (line/space, five procedural layout families, or an uploaded image),
dose, threshold and acid diffusion.

| Tab | What it shows |
|---|---|
| **Imaging** | mask, aerial image with printed and target contours, source, cut line, CD/NILS/EPE (updates live, ~0.1 s) |
| **Process window** | Bossung curves, CD-error focus-exposure map, EL-vs-DOF frontier |
| **OPC / ILT** | runs the chosen methods, metrics table, mask/image/process-window comparison, convergence, NPZ download |
| **Benchmark** | the held-out results with confidence intervals, figures and per-pattern examples |
| **Validation** | runs the 17 analytic checks |
| **Theory** | the equations below |

<img src="docs/images/app_imaging.png" alt="Imaging tab" width="100%">

<table><tr>
<td><img src="docs/images/app_opc_ilt.png" alt="OPC/ILT tab"></td>
<td><img src="docs/images/app_process_window.png" alt="Process window tab"></td>
</tr><tr>
<td><img src="docs/images/app_benchmark.png" alt="Benchmark tab"></td>
<td><img src="docs/images/app_validation.png" alt="Validation tab"></td>
</tr></table>

The front end is tested two ways: Streamlit's `AppTest` drives the script headlessly
(`tests/test_app.py`), and Playwright drives the real server in Chrome
(`tests/e2e/test_app_e2e.py`): selecting sources and patterns, switching to EUV, running the
process window, optimising a mask, running validation, and checking error messages.

## Physics and mathematics

All quantities are scalar (no polarisation) and the mask is a thin binary amplitude mask with
transmission $M(\mathbf x)\in\lbrace{}0,1\rbrace{}$ (1 = clear). Lengths in the code are metres.

<img src="docs/images/pipeline.png" alt="Mask, spectrum with shifted pupils, aerial image, printed resist" width="100%">

### 1. Projection optics

The pupil passes spatial frequencies up to $\mathrm{NA}/\lambda$:

```math
P(\mathbf f) = \mathrm{circ}\!\Big(\frac{\lambda|\mathbf f|}{\mathrm{NA}}\Big)\,
\exp\!\big(-i\pi\lambda\,\Delta z\,|\mathbf f|^2\big)\,
\exp\!\Big(i2\pi\sum_j c_j Z_j(\rho,\theta)\Big),\qquad \rho = \frac{\lambda|\mathbf f|}{\mathrm{NA}}
```

The defocus phase is the paraxial form; `defocus_model: exact` uses
$2\pi\Delta z\big(\sqrt{1/\lambda^2-|\mathbf f|^2}-1/\lambda\big)$, which equals the Optical Diffraction
Simulator's angular-spectrum propagator to round-off. $Z_j$ are Noll-indexed Zernike polynomials with RMS
coefficients $c_j$ in waves (Z8 = x-coma, Z9 = primary spherical).

### 2. Illumination

The source is an incoherent set of plane waves with directions $\mathbf s=\boldsymbol\sigma\,
\mathrm{NA}/\lambda$ and weights $w_s$ ($\sum w_s = 1$):

<img src="docs/images/sources.png" alt="The six source shapes and their sampling" width="100%">

Each shape is sampled on a square grid of step $\Delta\sigma$ with 8 × 8 sub-cells per point;
the weight is the fraction of the cell inside the shape (from the sub-cells), so the discrete
source matches the continuous shape's area to sub-cell accuracy, and the point set is symmetric
under $\mathbf s\to-\mathbf s$ (which makes images of real masks symmetric in focus).

### 3. Abbe imaging

Each source point illuminates the mask with a tilted plane wave; the image field is
band-limited by the shifted pupil, and intensities from different source points add:

```math
A_s(\mathbf x)=\mathcal F^{-1}\!\big[P(\mathbf f+\mathbf s)\,S(\mathbf f)\,\hat M(\mathbf f)\big],
\qquad I(\mathbf x)=\frac{1}{I_\text{clear}}\sum_s w_s\,|A_s(\mathbf x)|^2 .
```

$I_\text{clear}=\sum_s w_s|P(\mathbf s)|^2$ normalises an open frame to 1. For a pixelated mask
the factor

```math
S(\mathbf f)=\mathrm{sinc}(f_x\Delta x)\,\mathrm{sinc}(f_y\Delta y)
```

is the Fourier transform of one pixel. With it, the discrete spectrum equals the continuous
Fourier coefficients of the pixel-aligned layout, so images do not depend on the grid.

### 4. Hopkins / SOCS

Writing the Abbe sum as a quadratic form gives the transmission cross-coefficient
$\mathrm{TCC}(\mathbf f_1,\mathbf f_2)=\sum_s w_s P(\mathbf f_1+\mathbf s)P^{\ast}(\mathbf f_2+\mathbf s)$.
With the matrix $Q_{s,\mathbf f}=\sqrt{w_s}\,P(\mathbf f+\mathbf s)$ we have
$\mathrm{TCC}=Q^{H}Q$. Its SVD $Q=U\Sigma V^{H}$ factors the TCC into coherent kernels
(sum of coherent systems, SOCS):

```math
I(\mathbf x)=\frac{1}{I_\text{clear}}\sum_{k}\sigma_k^2\,
\big|\mathcal F^{-1}[V^{H}_k(\mathbf f)\,S(\mathbf f)\,\hat M(\mathbf f)]\big|^2 .
```

With all kernels this equals Abbe exactly. Keeping the leading $K$ kernels discards a fraction
$\sum_{k>K}\sigma_k^2/\sum_k\sigma_k^2$ of the TCC trace. The code keeps the smallest $K$ for
which that fraction is below `kernel_tol` (1 % by default: 48 kernels for disk σ = 0.5, image
error 3 × 10⁻⁴). Kernels are stored only on the pupil's frequency support.

<img src="docs/images/socs_kernels.png" alt="Leading SOCS kernels" width="100%">

### 5. Resist

The dose $D$ (relative to the clearing energy) multiplies the aerial image, acid diffusion blurs
it with a Gaussian of standard deviation $L_d$, and the resist clears where the latent image is
non-negative:

```math
V(\mathbf x)=D\,(G_{L_d}*I)(\mathbf x)-E_\text{th},\qquad
\text{printed}=\lbrace{}\mathbf x: V\ge 0\rbrace{},\qquad
C_\beta=\frac{1}{1+e^{-\beta V}} .
```

$C_\beta$ is the smooth resist used by ILT. **Dose anchoring:** at the nominal dose a reference
feature prints exactly to size. For 100 nm lines and spaces the image never reaches 0.5
($I_\max=0.488$), so with $E_\text{th}=0.5$ and $D=1$ nothing would print; dose-to-size gives
$D_0=1.634$, i.e. the clearing level is $E_\text{th}/D_0=0.306$.

### 6. Metrology

* **CD**: the latent image is interpolated exactly between samples by its band-limited Fourier
  series along the cut line, and the two level crossings are found by root finding.
* **NILS** $=\mathrm{CD}\,\big|\partial_x I\big|/I$ at the edge (image log-slope times CD).
* **EPE**: target edges are sampled every 10 nm (40 nm from corners excluded). At each sample the
  signed distance along the outward normal to the printed contour $V=0$ is found by cubic
  interpolation within a ±50 nm window. Positive = printed feature too large. A sample with no
  crossing is counted as *missing*.
* **Topology**: connected components of printed vs target give missing features, bridges and
  extra prints.
* **MRC**: minimum width and space (40 nm) by morphological opening/closing with a square
  structuring element.

### 7. Process window

For a CD site, the focus-exposure matrix gives $\mathrm{CD}(z, D)$. At each focus the dose
window $[D_\text{lo}(z), D_\text{hi}(z)]$ keeps CD within ±10 %; it is found by root finding
on the exact clearing condition. For a focus interval $[z_a, z_b]$ the usable latitude is
$\min D_\text{hi}-\max D_\text{lo}$, and

```math
\mathrm{DOF}(\mathrm{EL}) = \max\lbrace{}\,z_b-z_a : \min_{[z_a,z_b]}D_\text{hi}-\max_{[z_a,z_b]}D_\text{lo}\ \ge\ \mathrm{EL}\,\rbrace{}.
```

The **EL–DOF frontier** plots this curve. For 2D layouts a focus/dose condition *passes* when
every CD site is within ±10 %, no feature is missing or bridged and no EPE site is missing. The
**pass fraction** is the share of the 13 × 11 grid (±150 nm, ±10 % dose) that passes. The
**PV band** is the mean width of the band swept by the printed edge over |z| ≤ 75 nm and
±5 % dose.

### 8. Edge-based OPC

Target edges are cut into fragments of at least 40 nm. Each fragment $j$ moves along its outward
normal by a bias $b_j$; the mask is the target plus or minus an area-weighted strip of width
$|b_j|$. Every iteration images the mask at nominal focus and dose, measures the EPE $e_j$ at the
fragment's control point and updates

```math
b_j \leftarrow \mathrm{clip}\Big(b_j-\eta\,\frac{e_j}{s_j},\ b_j^{\min},\ b_j^{\max}\Big),
```

with damping $\eta=0.7$. The local MEEF $s_j=\partial e_j/\partial b_j$ comes from one extra
image with every bias moved by 2 nm. The limits $b_j^{\min},b_j^{\max}$ come from the mask
rules: each side may use half of the slack, so neither the feature nor the gap to its neighbour
falls below 40 nm (and $|b_j|\le 40$ nm). A step that increases the mean squared EPE over all
evaluation sites is reverted and the damping halved, so the objective never increases.

### 9. Inverse lithography

The mask is a free pixel field $\theta\in[0,1]^{N}$ mapped through a blur and a projection
(the "filter-and-project" scheme from topology optimisation):

```math
m=\mathrm{sigmoid}\big(\kappa\,(G_r*\theta-\tfrac12)\big),\qquad r=16\ \text{nm},
```

so features narrower than the blur cannot form. The loss sums over focus/dose corners $c$:

```math
\mathcal L(\theta)=\sum_c w_c\,\overline{\big(C_{\beta}(V_c)-T\big)^2}
+\alpha\,\mathrm{TV}_\varepsilon(m)+\gamma\,\overline{m(1-m)},
```

where $\mathrm{TV}_\varepsilon=\overline{\sqrt{|\nabla m|^2+\varepsilon^2}}$ and the last term
pushes towards a binary mask. The corners are nominal (weight 0.5) plus (0, ±5 % dose) and
(50 nm, ±5 % dose) at 0.125 each.

**Adjoint gradient.** With $G=\partial\mathcal L/\partial I$ and the SOCS fields
$A_k=\mathcal F^{-1}[H_kS\hat m]$:

```math
\frac{\partial\mathcal L}{\partial m}=\frac{2}{I_\text{clear}}\,\mathrm{Re}\,\mathcal F^{-1}
\Big[S^{*}\sum_k\sigma_k^2\,H_k^{*}\,\mathcal F\big(G\,A_k\big)\Big],
```

followed by the chain rule through the sigmoid and the blur. One iteration costs one forward
and one adjoint image per focus. Optimisation uses Adam (learning rate 0.05) with projection
onto [0, 1]. The resist steepness β grows geometrically from 20 to 80 and κ from 4 to 32 over 150
iterations. Finally the mask is thresholded at 0.5 and an MRC clean-up (opening/closing) keeps
whichever iterate has the fewest violations.

### 10. Rayleigh scaling

```math
\mathrm{CD}_\min=k_1\frac{\lambda}{\mathrm{NA}},\qquad \mathrm{DOF}=k_2\frac{\lambda}{\mathrm{NA}^2}.
```

$k_1$ and $k_2$ depend on the illumination, the resist and the specification; the imaging
studies below measure them for this model.

## Validation

`lithography validate` (also a tab in the app and part of `pytest`) compares the code with
closed-form results and exact identities:

| # | Check | Measured | Tolerance |
|---|---|---|---|
| 1 | Clear mask images to exactly 1 (3 sources, 2 foci, aberrations) | 5.3 × 10⁻¹⁵ | 10⁻¹² |
| 2 | Coherent three-beam image of a sinusoidal mask, with defocus, vs closed form | 1.3 × 10⁻¹⁵ | 10⁻¹² |
| 3 | Coherent cut-off: a grating beyond NA/λ images flat | 1.1 × 10⁻¹⁶ | 10⁻¹² |
| 4 | Sinusoidal mask, sampled disk source (step 0.1) vs continuous-source closed form (circle overlaps) | 1.2 × 10⁻² | 2 × 10⁻² |
| 5 | Source refinement 0.1 → 0.05 changes the 100 nm L/S image by | 7.2 × 10⁻³ | 2 × 10⁻² |
| 6 | Rasterised 100 nm L/S vs analytic sinc diffraction orders (60 nm defocus) | 1.8 × 10⁻¹⁵ | 10⁻¹² |
| 7 | Abbe = full-rank SOCS (TCC factorisation) | 1.7 × 10⁻¹⁵ | 10⁻¹² |
| 8 | Shifted-pupil Abbe = the manual's tilted-mask form | 4.4 × 10⁻¹⁶ | 10⁻¹² |
| 9 | Default SOCS truncation (48 of 97 kernels) vs Abbe | 1.7 × 10⁻⁴ | 10⁻³ |
| 10 | Defocus symmetry $I(+z)=I(-z)$ (symmetric source, no aberrations) | 5.0 × 10⁻¹⁶ | 10⁻¹² |
| 11 | Exact defocus = Optical Diffraction Simulator's angular-spectrum propagator | 4.6 × 10⁻¹⁶ | 10⁻¹² |
| 12 | Grid independence with the pixel factor (5 nm vs 5/3 nm grid) | 1.1 × 10⁻¹⁵ | 10⁻¹² |
| 13 | Area-weighted rasterisation of an off-grid rectangle conserves area | 2.2 × 10⁻¹⁶ | 10⁻¹² |
| 14 | CD of a cosine profile vs the arccos formula [nm] | 6.6 × 10⁻¹⁴ | 10⁻⁶ |
| 15 | Cubic EPE vs exact (Fourier-interpolated) edge position [nm] | 2.3 × 10⁻⁴ | 10⁻³ |
| 16 | ILT adjoint gradient vs central differences, 12 directions (relative) | 2.0 × 10⁻⁹ | 10⁻³ |
| 17 | ILT gradient vs PyTorch autograd (relative) | 7.5 × 10⁻¹⁶ | 10⁻¹⁰ |

Check 4 is limited by sampling the continuous disk with 97 points; it falls with the step
(below).

## Results

### Reference experiment: 193 nm, NA 0.85, 100 nm lines and spaces

`lithography simulate --config configs/duv.yaml` (8 s):

<img src="docs/images/duv_summary.png" alt="Mask, aerial image, printed contours" width="100%">
<img src="docs/images/duv_process_window.png" alt="Bossung curves, focus-exposure map, EL vs DOF" width="100%">

The Bossung curves are flat near best focus and bend symmetrically. The ±10 % CD window spans
0.915–1.102 relative dose at best focus, and the EL–DOF frontier drops from 450 nm (any latitude)
to zero at 18.7 % latitude.

### EUV-like setting: 13.5 nm, NA 0.33, 20 nm lines and spaces

`configs/euv.yaml` (annulus σ 0.5–0.9, 3 nm acid diffusion, 1 nm pixels). It prints to size
with NILS 2.26 (k₁ = 0.49), DOF 330 / 280 / 240 nm at 5 / 8 / 10 % EL and maximum EL 20.3 %.
This is a **scalar thin-mask** model; real EUV needs mask-3D effects, oblique incidence and
reflective optics, which are out of scope.

<img src="docs/images/euv_process_window.png" alt="EUV-like process window" width="100%">

### Partial coherence (`experiments/imaging_studies.py`)

<img src="docs/images/coherence.png" alt="Contrast, NILS and DOF vs sigma" width="100%">

| σ | Contrast | NILS | Max EL | DOF @ 8 % EL |
|---|---|---|---|---|
| 0.0 – 0.1 | 0 (flat image) | – | – | – |
| 0.2 | 0.18 | 0.56 | 5.6 % | 0 nm |
| 0.3 | 0.43 | 1.34 | 13.4 % | 180 nm |
| 0.5 | 0.59 | 1.86 | 18.7 % | 300 nm |
| 0.7 | 0.64 | 2.00 | 20.1 % | 440 nm |
| 0.9 | 0.64 | 2.02 | 20.3 % | 480 nm |

At 200 nm pitch the ±1st diffraction orders sit at 1/p = 5.0 µm⁻¹, outside the pupil radius
NA/λ = 4.40 µm⁻¹ (in σ units: 1.136). Coherent light (σ = 0) therefore images only the zero order: a perfectly flat image. An
order enters once σ > 0.136, and larger σ lets more of the ±1st order through, so contrast and
DOF grow.

### Resolution scaling

The smallest printable half-pitch (NILS ≥ 1 at σ = 0.5) follows
CD<sub>min</sub> = k₁ λ/NA with **k₁ = 0.39–0.40** for 193, 248 and 365 nm at every NA tried:

<img src="docs/images/rayleigh.png" alt="Minimum half-pitch vs lambda/NA" width="70%">

### Source sampling and SOCS accuracy/speed

<table><tr>
<td><img src="docs/images/source_sampling.png" alt="Source sampling convergence"></td>
<td><img src="docs/images/socs_speed.png" alt="SOCS kernels vs error and time"></td>
</tr></table>

| Source step | Points | Error vs continuous disk |
|---|---|---|
| 0.4 | 9 | 11.3 % |
| 0.2 | 25 | 4.4 % |
| **0.1** (default) | 97 | 1.26 % |
| 0.05 | 349 | 0.07 % |
| 0.0125 | 5185 | 0.03 % |

The error does not fall monotonically: a coarse lattice can land by chance near the circle's
edge. Steps of 0.1 or finer stay within ~1 %.

| kernel_tol | Kernels | Max image error | Image time |
|---|---|---|---|
| 0.1 | 5 | 9.4 × 10⁻³ | 5.6 ms |
| 0.03 (optimisation) | 22 | 1.0 × 10⁻³ | 17 ms |
| **0.01** (default) | 48 | 3.2 × 10⁻⁴ | 33 ms |
| 0 (exact) | 97 | 1.6 × 10⁻¹⁵ | 66 ms |
| Abbe (97 source points) | – | reference | 232 ms |

(256 × 256 grid, Apple M1, 8 cores.)

<img src="docs/images/focus_profiles.png" alt="Aerial image cut lines through focus" width="80%">

### OPC vs ILT benchmark (`experiments/benchmark.py`, 30 min)

**Protocol.**
1. **Tuning.** Hyper-parameters were chosen on two *tuning* families (dense trenches, isolated
   trenches; 3 layouts each): ILT blur r ∈ {8, 12, 16} nm × TV weight ∈ {0.002, 0.01}; OPC
   fragment length ∈ {30, 40, 60} nm. Chosen: r = 16 nm, TV 0.002, fragments 40 nm.
2. **Test.** Everything was then frozen and run on 20 layouts from five *unseen* families
   (line ends, elbows, contact arrays, tees, random Manhattan clips), 4 seeds each.
3. **Scoring.** One shared evaluator scores all masks on a 3× finer grid (5/3 nm pixels) over
   13 foci × 11 doses.
4. **Statistics.** Intervals are percentile bootstrap (10 000 resamples) over the 20 layouts;
   paired differences compare methods on the same layout.

<img src="docs/images/benchmark_bars.png" alt="Per-family EPE, pass fraction and PV band" width="100%">
<img src="docs/images/benchmark_scatter.png" alt="Per-pattern OPC vs ILT" width="85%">

| Paired difference (95 % CI) | PW pass fraction | EPE rms [nm] | PV band [nm] |
|---|---|---|---|
| ILT corners − OPC | −0.029 [−0.101, +0.037] | +0.06 [−0.37, +0.68] | +0.22 [−0.10, +0.41] |
| ILT nominal − OPC | **−0.048 [−0.095, −0.007]** | −0.26 [−0.94, +0.13] | **+0.39 [+0.26, +0.50]** |
| ILT at OPC budget − OPC | **−0.25 [−0.35, −0.14]** | **+3.37 [+2.68, +3.69]** | −0.44 [−0.68, −0.35] |
| ILT corners − ILT nominal | +0.019 [−0.056, +0.090] | +0.25 [−0.23, +0.58] | **−0.19 [−0.24, −0.10]** |

Bold: the interval excludes zero.

**Per family.** ILT has the lowest nominal EPE on elbows, contacts, tees and random clips; OPC
wins clearly on **line ends** (3.0 vs 4.0–4.5 nm), where moving a single end fragment is exactly
the right degree of freedom. ILT-corners has the highest pass fraction on elbows (0.78 vs 0.73)
and random clips (0.66, tied with OPC). In the case below, ILT grows assist-like features
around isolated parts of the clip:

<img src="docs/images/example_random_clip_400.png" alt="Example: random clip, three methods" width="85%">

<details><summary>More examples (line ends, elbows, contacts, tees)</summary>

<img src="docs/images/example_line_ends_0.png" alt="line ends" width="85%">
<img src="docs/images/example_elbows_100.png" alt="elbows" width="85%">
<img src="docs/images/example_contacts_200.png" alt="contacts" width="85%">
<img src="docs/images/example_tees_300.png" alt="tees" width="85%">

</details>

**Ablations** (ILT with focus/dose corners on 10 layouts, fast 7 × 5 evaluation):

<img src="docs/images/ablations.png" alt="ILT ablations" width="100%">

| Variant | EPE rms | PW pass | MRC violations | Vertices |
|---|---|---|---|---|
| chosen | 3.38 nm | 0.53 | 2.6 | 333 |
| no TV term | 3.44 nm | 0.52 | 2.5 | 330 |
| **no blur (pixel ILT)** | **7.06 nm** | 0.47 | 2.1 | 223 |
| no binarisation term | 2.67 nm | 0.57 | 4.5 | **1275** |
| no MRC clean-up | 2.67 nm | 0.55 | **20.5** | 453 |
| nominal corner only | 3.47 nm | 0.49 | 1.9 | 327 |
| source step 0.2 / 0.05 | 3.48 / 2.93 nm | 0.52 / 0.53 | 2.3 / 1.7 | 318 / 333 |

What the ablations show:
* The blur is essential. Without it the optimiser makes sub-resolution pixel noise that
  the threshold-and-clean-up step destroys, and EPE doubles.
* Mask manufacturability costs accuracy: MRC clean-up adds ~0.7 nm EPE, and the binarisation
  term adds ~0.7 nm while cutting the vertex count 4×.
* The TV term barely matters once the blur is present.

<img src="docs/images/convergence_all.png" alt="Convergence of OPC and ILT on all held-out layouts" width="85%">

## Architecture

```
lithography/
├── geometry.py        rectangles, exact pixel coverage, rasterisation, fine-grid resampling
├── source.py          source shapes and area-weighted sampling
├── pupil.py           Optics (λ, NA, defocus model, Zernikes), pupil function, pixel factor
├── imaging.py         Imager: Abbe, tilted-mask Abbe, SOCS kernels (cached, sparse), aerial + VJP
├── resist.py          threshold/sigmoid resist with diffusion, latent image and its VJP
├── metrics.py         edges, EPE, CD (Fourier interpolation), NILS, topology, MRC, clean-up
├── patterns.py        line/space, anchor trenches, 7 procedural layout families, datasets
├── process_window.py  dose-to-size, CD and EPE sweeps, dose latitude, EL–DOF, PV band
├── opc.py             fragmentation, fragment masks, OPC loop
├── ilt.py             filter-and-project map, loss, adjoint gradient, Adam loop
├── torch_model.py     optional PyTorch re-implementation for the autograd cross-check
├── analytic.py        closed forms used by validation
├── validation.py      the 17 checks
├── evaluation.py      shared fine-grid evaluator used by every comparison
├── model.py           YAML/dict → Setup (grid, optics, source, imager, resist, pattern)
├── simulate.py        forward run → HDF5, CSV, JSON, figures
├── optimize.py        OPC/ILT runs, comparison and convergence figures
├── explorer.py        front-end logic (pure Python, tested without Streamlit)
├── plotting.py, io.py, cli.py
app/streamlit_app.py   the explorer (thin layer over explorer.py)
experiments/           imaging_studies.py, benchmark.py, plot_benchmark.py
configs/               duv.yaml, euv.yaml, opc.yaml, ilt.yaml
docs/                  report.md, decision_log.md, make_figures.py, images/
notebooks/             litho_walkthrough.ipynb
```

Design choices (why each one) are in [docs/decision_log.md](docs/decision_log.md); the full
write-up is [docs/report.md](docs/report.md).

## Testing

```bash
pytest                                  # 102 tests: core, physics, optimisation, CLI, AppTest
pytest -m e2e --browser-channel chrome  # 8 Playwright tests against the running app
ruff check . && ruff format --check .
```

| Suite | Count | What it covers |
|---|---|---|
| `test_core.py` | 45 | geometry, sources, pupil, imaging identities, resist, metrology, patterns |
| `test_physics.py` | 30 | every validation check, process-window maths, defocus, aberrations |
| `test_optimization.py` | 13 | fragments, OPC convergence and MRC, ILT gradients (FD + torch), budgets, evaluator |
| `test_cli.py` | 7 | configs, CLI subcommands, output files, I/O round trips |
| `test_app.py` | 7 | Streamlit AppTest: imaging, defocus, EUV switch, errors, PW, OPC, validation |
| `e2e/test_app_e2e.py` | 8 | real browser: every tab, source/pattern selection, error display |

CI runs lint, the full suite and the CLI on Ubuntu and macOS with Python 3.11 and 3.12, plus the
browser tests on Ubuntu.

## Reproducing everything

```bash
make results     # duv, euv, opc, ilt configs + imaging studies   (~5 min)
make benchmark   # tuning, held-out test, ablations, statistics     (~30 min, Apple M1)
make figures     # docs/images/*
make notebook    # execute notebooks/litho_walkthrough.ipynb
```

Every run writes `run.json` with the configuration, package versions, git commit and hardware.

## Limitations

* **Scalar, thin mask.** No polarisation (matters above NA ≈ 0.7 for high-contrast imaging), no
  mask topography (3D mask effects), no immersion, no flare. The EUV-like setting is
  illustrative only.
* **Simple resist.** Constant threshold plus Gaussian diffusion, no development kinetics, no
  standing waves, no stochastic effects (no LER or photon shot noise).
* **Small clips.** 1.28 µm tiles with periodic boundaries; no full-chip partitioning.
* **Manhattan masks.** ILT masks are pixel masks cleaned by morphological MRC. Real curvilinear
  mask rules and mask-writer fracturing are not modelled.
* **Benchmark scope.** 20 layouts at one node. The conclusion "ILT does not beat OPC here" is
  specific to this setting (k₁ ≈ 0.44 for the anchor pitch, simple resist, Manhattan clean-up).
  ILT's advantage reported in the literature comes from harder settings (smaller k₁, contact
  holes with assist features, free-form masks).

## Citing, contributing, license

* Cite with [CITATION.cff](CITATION.cff).
* Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the
  [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues as described in
  [SECURITY.md](SECURITY.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).
* [MIT License](LICENSE), © 2026 CommonCapital.
# Computational-Lithography-Simulator
