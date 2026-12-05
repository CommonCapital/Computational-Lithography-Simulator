# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- `measure_cd` crashed (`zero-size array to reduction operation maximum`) when every
  edge crossing of a profile lay on one side of the CD site, which happens when the
  measured feature fills most of the period (e.g. a line-end gap at extreme defocus and
  dose). The bracketing edge is now found by wrapping around the period. Results for
  all profiles that did not crash are unchanged. Found by the OPC vs ILT regime study.

## [1.0.0] - 2026-12-05

### Added
- Partially coherent imaging: Abbe (shifted pupil and tilted mask forms) and
  Hopkins/SOCS with controlled kernel truncation, sparse kernels and chunked images;
  pixel-aperture correction; paraxial and exact defocus; Zernike aberrations.
- Illumination: coherent, disk, annulus, dipole, quadrupole and quasar sources with
  area-weighted, inversion-symmetric sampling.
- Resist: threshold and sigmoid models with Gaussian acid diffusion; dose-to-size
  anchoring.
- Metrology: CD by band-limited (Fourier) interpolation, NILS, edge-placement error
  along edge normals, IoU, topology checks, vertex count and Manhattan mask rules.
- Process windows: focus-exposure matrices, Bossung curves, exposure latitude vs depth
  of focus, EPE sweeps and PV bands.
- Edge-based OPC (fragments, MEEF-scaled updates, mask-rule bias limits) and inverse
  lithography (filter-and-project parametrisation, adjoint gradient, multi-corner
  focus/dose objective, Adam, MRC clean-up).
- Optional PyTorch autograd cross-check of the ILT gradient.
- 17-check analytic validation suite; CLI (`lithography simulate | optimize | validate |
  info`); held-out OPC vs ILT benchmark with ablations and bootstrap intervals;
  imaging studies (coherence, Rayleigh scaling, source sampling, SOCS accuracy).
- Streamlit explorer with imaging, process window, OPC/ILT, benchmark, validation and
  theory tabs; AppTest and Playwright browser tests.
- Walkthrough notebook, technical report and decision log.
