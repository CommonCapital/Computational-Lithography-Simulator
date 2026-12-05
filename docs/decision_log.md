# Decision log

Each entry records a design choice, the alternatives considered, and the evidence behind it.

## D1. Reuse the Optical Diffraction Simulator instead of re-implementing the optics basics

**Decision.** Depend on `optics-diffraction` ([Optical Diffraction Simulator](https://github.com/CommonCapital/Optical-Diffraction-Simulator)), pinned to a commit, for `optics.Grid`
(pixel-centred sampling, `[y, x]` indexing), Noll-indexed Zernike polynomials and the
angular-spectrum propagator.
**Why.** One sampling convention across the series, and an *independent* check: validation
check 11 compares this project's exact-defocus pupil with that package's propagator (agreement
4.6 × 10⁻¹⁶).
**Cost.** Installing pulls a Git dependency; pinning the commit keeps builds reproducible.

## D2. Pixel-aperture factor in the imaging equation

**Decision.** Multiply the mask spectrum by $S(\mathbf f)=\mathrm{sinc}(f_x\Delta x)
\mathrm{sinc}(f_y\Delta y)$.
**Why.** Without it the discrete spectrum of a pixelated mask is that of a set of Dirac samples,
and images change with the pixel size. With it, the image of a pixel-aligned layout is
grid-independent (check 12: 5 nm vs 5/3 nm grid agree to 1.1 × 10⁻¹⁵), and the evaluator can
score masks on a finer grid than the optimiser uses.
**Pitfall found.** An early version applied $S$ inside the SOCS kernels *and* to the spectrum.
The full-rank SOCS = Abbe check caught it.

## D3. Dose anchoring (dose-to-size)

**Decision.** Set the nominal dose so that a reference feature prints exactly to size at best
focus: for 1D runs the simulated grating itself, for 2D runs 100 nm trenches at 200 nm pitch.
**Why.** With $E_\text{th}=0.5$ and $D=1$, a 100 nm line/space grating never prints:
$I_\max=0.488$. Any fixed dose would favour one pattern. Anchoring is what a fab does: it
calibrates the dose on an anchor feature. The resulting $D_0=1.634$ (1D) and $1.686$ (2D) are
reported with every result.

## D4. 240 × 256 tile for the line/space reference run

**Decision.** The 1D reference grating uses 240 pixels across (1.2 µm = exactly 6 periods of
200 nm).
**Why.** The FFT makes the tile periodic. A 256-pixel tile (1.28 µm) is 6.4 periods, so the
periodic copy would have a seam with a 40 nm defect that perturbs CDs. Line/space grids in the
app are likewise sized to whole periods.

## D5. SOCS with controlled truncation; sparse kernels

**Decision.** Keep the smallest number of kernels whose discarded fraction of the TCC trace is
below `kernel_tol`: 1 % by default (48 kernels, image error 3 × 10⁻⁴), 3 % during optimisation
(22 kernels, 1 × 10⁻³). Store kernels only on the pupil support and image in chunks.
**Why.** SOCS images are 7× faster than Abbe at the default (33 vs 232 ms) and the error is
far below metrology tolerances. Storing dense kernels for 13 foci on the 768² evaluation grid
needed ~6 GB; sparse storage and chunking bring evaluation to ~4.5 s per mask with bounded
memory.

## D6. Filter-and-project ILT parametrisation

**Decision.** Optimise $\theta$ and map it to the mask by
$m=\mathrm{sigmoid}(\kappa(G_r\ast \theta-\frac12))$ with $r=16$ nm, annealing κ from 4 to 32.
**Why.** Pixel ILT ($m=\theta$) produced features 30–35 nm wide that the binarisation and
MRC clean-up destroyed, so post-processed EPE was poor. The ablation confirms it: without the
blur, EPE rises from 3.4 nm to 7.1 nm. The blur sets a minimum feature size by construction,
the same device topology optimisation uses.
**Selection.** r ∈ {8, 12, 16} nm was chosen on the tuning families only (16 nm won).

## D7. Manhattan mask-rule check by morphology

**Decision.** Minimum width/space of 40 nm checked by opening/closing with a square structuring
element; ILT masks are cleaned by alternating opening/closing, keeping the iterate with the
fewest violations.
**Why.** Simple, deterministic and the same rule for OPC and ILT. OPC enforces rules through its
bias limits; ILT needs an explicit clean-up.
**Limitation.** Real curvilinear mask rules (curvature, area, mask-writer shots) are not modelled.
This choice penalises ILT, and the benchmark discussion says so.

## D8. CD-based process-window criterion; EPE criteria secondary

**Decision.** A focus/dose condition *passes* when all CD sites are within ±10 %, topology is
correct and no EPE site is missing. Pass fractions at |EPE| ≤ 5 nm and ≤ 10 nm are reported as
secondary metrics.
**Why.** A first version required every EPE sample within 5 nm. Corner rounding alone violates
that, so every method scored ~0 % and the metric could not rank them. ±10 % CD is the industry's
usual process-window specification.

## D9. Odd refinement factor for the evaluation grid

**Decision.** The evaluator uses a 3× finer grid (5/3 nm pixels), built by nearest-neighbour
up-sampling with a roll that keeps pixel centres aligned.
**Why.** The `optics.Grid` is pixel-centred. With an even factor the fine pixel centres cannot
coincide with the coarse ones, so the up-sampled mask would shift by half a fine pixel. With an
odd factor every coarse pixel maps to an exact 3 × 3 block.

## D10. PyTorch optional, adjoint gradient hand-written

**Decision.** The ILT gradient is derived by hand (adjoint of SOCS, resist, diffusion,
filter-and-project) in NumPy. PyTorch is an optional extra used only for a cross-check.
**Why.** NumPy/SciPy only keeps installation light. The derivation is verified twice:
finite differences (2 × 10⁻⁹) and autograd (7 × 10⁻¹⁶).

## D11. Held-out benchmark protocol

**Decision.** Two tuning families for hyper-parameter selection; five different families
for testing; one shared evaluator on a finer grid; paired bootstrap intervals; a
budget-matched ILT arm.
**Why.** Tuning and testing on the same layouts would overstate both methods. The
budget-matched arm separates "ILT is better" from "ILT spends more compute". The result is
negative for ILT at this setting, and it is reported as such.

## D12. Pareto EL–DOF frontier

**Decision.** `el_dof` returns the Pareto frontier: for each exposure latitude, the largest depth
of focus. It merges latitudes equal to round-off.
**Why.** The first version returned every (latitude, focus-interval) pair visited, about
4 000 rows for the reference run. The plot looked correct only because the envelope dominated
visually. A unit test now asserts the frontier is monotone and reproduces the DOF values.
