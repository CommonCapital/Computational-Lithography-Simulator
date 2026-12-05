# Computational lithography: imaging, process windows, OPC and ILT

*Technical report, version 1.0.0 (2026-12-05).*

## Abstract

We built and validated a scalar model of optical projection lithography:
* partially coherent imaging by the Abbe and Hopkins/SOCS methods;
* a threshold resist with acid diffusion;
* contour metrology (CD, NILS, EPE) and focus-exposure process windows;
* two mask-correction methods: edge-based OPC and adjoint-gradient ILT.

Seventeen analytic checks pass, thirteen at round-off. For the reference case (193 nm,
NA 0.85, disk σ = 0.5, 100 nm lines and spaces, k₁ = 0.44), dose-to-size is 1.634 × E<sub>th</sub>,
NILS is 1.86, and depth of focus is 310 nm at 8 % exposure latitude.

On 20 held-out layouts, both correction methods cut the edge-placement error by ~80 %. ILT
did not beat OPC:
* EPE difference −0.26 nm, 95 % CI [−0.94, 0.13];
* process-window pass fraction 0.048 lower, CI [−0.095, −0.007];
* 9–18× more image evaluations and 7× more mask-rule violations.

## 1. Model

**Optics.** Thin binary mask $M$, circular pupil of radius NA/λ with defocus and Zernike
phase, incoherent source points $\mathbf s$ with weights $w_s$:

```math
I=\frac{1}{I_\text{clear}}\sum_s w_s\left|\mathcal F^{-1}[P(\mathbf f+\mathbf s)S(\mathbf f)\hat M]\right|^2 .
```

The pixel factor $S$ makes the discrete spectrum equal to the continuous one for pixel-aligned
layouts. The Hopkins form factors $Q_{s,\mathbf f}=\sqrt{w_s}P(\mathbf f+\mathbf s)$ by SVD
into SOCS kernels; truncation discards ≤ 1 % of the TCC trace.

**Resist.** $V=D\,G_{L_d}\ast I-E_\text{th}$, printed where $V\ge0$; smooth version
$C_\beta=\mathrm{sigmoid}(\beta V)$. The nominal dose is anchored by dose-to-size
(decision D3).

**Metrology.**
* CD by band-limited interpolation and root finding.
* NILS = CD·|∂I/∂x|/I.
* EPE along edge normals by cubic interpolation, every 10 nm, excluding 40 nm at corners.
* Topology by connected components.
* MRC: 40 nm width/space by morphology.

**Process window.** Focus −150…150 nm (13 values) × dose 0.9…1.1 (11 values). Pass = all CD
sites within ±10 %, correct topology, no missing EPE site. DOF(EL) is taken from the dose
limits found by root finding. PV band: mean edge spread over |z| ≤ 75 nm and ±5 % dose.

## 2. Correction methods

**OPC.** Fragments ≥ 40 nm with bias $b_j$:
* update $b_j\leftarrow b_j-0.7\,e_j/s_j$, where $s_j$ is the local MEEF from one perturbed
  image;
* clamp $b_j$ to mask-rule limits;
* reject a step that increases the loss and halve the damping.

**ILT.**
* Parametrisation $m=\mathrm{sigmoid}(\kappa(G_{16\,\text{nm}}\ast \theta-\frac12))$.
* Loss = weighted mean squared error of $C_\beta$ over five focus/dose corners
  + 0.002·TV + 0.05·mean m(1−m).
* Hand-written adjoint gradient, Adam (lr 0.05) for 150 iterations, with β from 20 to 80 and
  κ from 4 to 32.
* Finally: threshold, then MRC clean-up.

## 3. Validation

| Check | Result |
|---|---|
| Identities (clear field, coherent closed forms, cut-off, analytic grating orders, Abbe = full SOCS, shifted pupil = tilted mask, defocus symmetry, optics-diffraction propagator, grid independence, rasterised area) | 4 × 10⁻¹⁶ – 5 × 10⁻¹⁵ |
| Partial coherence vs continuous disk (97-point source) | 1.2 % |
| Source refinement 0.1 → 0.05 | 0.7 % |
| SOCS truncation (48 of 97 kernels) | 1.7 × 10⁻⁴ |
| CD on a cosine / EPE interpolation | 6.6 × 10⁻¹⁴ nm / 2.3 × 10⁻⁴ nm |
| ILT gradient vs finite differences / PyTorch | 2.0 × 10⁻⁹ / 7.5 × 10⁻¹⁶ |

## 4. Forward-imaging results

**Reference case.**

| Quantity | Value |
|---|---|
| Image | I<sub>max</sub> 0.488, I<sub>min</sub> 0.126, contrast 0.59 |
| Dose and printing | dose-to-size 1.634, CD 100.00 nm, NILS 1.86 |
| DOF at EL ≥ 0 / 5 / 8 / 10 % | 450 / 360 / 310 / 270 nm |
| Maximum EL | 18.7 % |

Through ±150 nm of focus at nominal dose the CD changes by only 0.2 nm, because the anchor
dose sits near the iso-focal point.

**Coherence.** The first orders of the 200 nm pitch lie outside the pupil (σ-units 1.136), so
coherent illumination gives a flat image. As σ grows from 0.3 to 0.9:
* contrast rises from 0.43 to 0.64;
* NILS rises from 1.34 to 2.02;
* DOF at 8 % EL rises from 180 to 480 nm.

**Rayleigh.** The minimum printable half-pitch (NILS ≥ 1, σ 0.5) gives k₁ = 0.39–0.40 at
193, 248 and 365 nm across NA 0.5–0.9.

**EUV-like (scalar).** 20 nm lines and spaces at 13.5 nm, NA 0.33, annulus 0.5–0.9, 3 nm
diffusion: NILS 2.26, DOF 280 nm at 8 % EL.

**Numerics.**
* Source step 0.1 → 1.26 % error vs the continuous disk.
* SOCS at 1 % truncation is 7× faster than Abbe (33 vs 232 ms on 256², Apple M1).

## 5. Correction benchmark

**Protocol.**
* Tuning: dense and isolated trenches, 3 layouts each; ILT blur and TV weight, OPC fragment
  length.
* Test: line ends, elbows, contacts, tees and random Manhattan clips, 4 layouts each.
* Scoring: one shared evaluator on a 3× finer grid.
* Statistics: bootstrap intervals over layouts (paired for differences).

| Method | EPE rms (median) | PW pass (mean) | PV band | MRC (total) | Vertices | Evaluations |
|---|---|---|---|---|---|---|
| none | 12.86 nm | 0.19 | 5.12 nm | 0 | 8 | 0 |
| OPC | 2.98 nm | 0.59 | 5.81 nm | 6 | 91 | 34 |
| ILT nominal | 2.67 nm | 0.54 | 6.38 nm | 43 | 306 | 300 |
| ILT at OPC budget | 6.11 nm | 0.34 | 5.24 nm | 1 | 136 | 33 |
| ILT corners | 3.23 nm | 0.56 | 6.34 nm | 44 | 300 | 600 |

**Paired differences (95 % CI).**

| Comparison | Pass fraction | EPE | PV band |
|---|---|---|---|
| ILT corners − OPC | −0.029 [−0.101, 0.037] | +0.06 [−0.37, 0.68] nm | +0.22 [−0.10, 0.41] nm |
| ILT corners − ILT nominal | +0.019 [−0.056, 0.090] | — | −0.19 [−0.24, −0.10] nm |

**Per family.** ILT has the lowest nominal EPE on 4 of 5 families. OPC wins on line ends.

**Ablations** (10 layouts):

| Variant | Effect |
|---|---|
| Remove the blur | EPE 3.4 → 7.1 nm |
| Remove MRC clean-up | EPE −0.7 nm, MRC violations 8× |
| Remove the binarisation term | EPE −0.7 nm, vertices ×3.8 |
| Remove TV | no effect |
| Nominal-only ILT | lower pass fraction (0.49 vs 0.53) |

## 6. Discussion

At k₁ ≈ 0.44 with a constant-threshold resist and Manhattan mask rules, edge-based OPC is a
strong baseline. Its degrees of freedom (edge biases) are the ones that matter, and it respects
mask rules by construction. ILT's extra freedom shows up as small, real gains on some
2D layouts (elbows, random clips) and as assist-like features, but the mask-rule clean-up and
binarisation take back roughly what the freedom gains. Multi-corner optimisation reduced the PV
band without improving the pass fraction.

These conclusions depend on the setting. Smaller k₁, isolated contacts needing assist features,
curvilinear mask rules or a calibrated resist could change them; the code supports such studies
by changing the configuration.

## 7. Limitations

* Scalar thin-mask optics: no polarisation, mask 3D effects, flare or immersion.
* Simple resist; no stochastic effects.
* Periodic 1.28 µm clips.
* Manhattan MRC.
* One node and 20 test layouts.

## 8. Reproducibility

`make results`, `make benchmark` (30 min on an Apple M1) and `make figures` regenerate every
number and figure. Each run stores its configuration, package versions, git commit and hardware
in `run.json` or `summary.json`.
