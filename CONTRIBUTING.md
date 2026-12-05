# Contributing

Thanks for your interest. Bug reports, physics corrections, new validation cases,
new source or resist models, better correction methods and documentation fixes are
all welcome.

## Development setup

You need Python ≥ 3.11. Everything is pure Python (NumPy/SciPy); PyTorch is optional
and only used to cross-check the hand-written ILT gradient.

```bash
git clone https://github.com/CommonCapital/Computational-Lithography-Simulator.git
cd Computational-Lithography-Simulator
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"              # pulls optics-diffraction from GitHub
```

## Before you open a pull request

```bash
ruff check . && ruff format --check .        # lint and formatting
pytest                                        # physics, optimisation, CLI, AppTest
lithography validate                          # 17 analytic checks
playwright install chromium && pytest -m e2e  # browser end-to-end tests
```

## Ground rules

- **Physics first.** Every new feature needs a test against an analytic result, an
  exact identity or an independent method, not only a regression snapshot.
- **Gradients are tested.** Any change to the ILT objective must keep
  `test_full_ilt_gradient_matches_finite_differences` and the PyTorch parity test
  passing.
- **Units and indexing.** SI units inside the library (metres); arrays indexed `[y, x]`
  on the Optical Diffraction Simulator's pixel-centred `optics.Grid`; layouts snap to the 5 nm design grid.
- **Honest numbers.** Compare correction methods on the held-out families only, with
  the same evaluator, and report negative results. Hyper-parameters are chosen on the
  tuning families, never on the test set.
- **Reproducibility.** Experiments write their configuration, versions and git commit
  (see `lithography.io.run_metadata`).
- Keep pull requests focused, and add a line to `CHANGELOG.md` under "Unreleased".

## Reporting bugs

[Open an issue](https://github.com/CommonCapital/Computational-Lithography-Simulator/issues/new/choose) with the config or code that
reproduces the problem, what you expected (ideally with a formula or reference), and
what you got.

By contributing you agree that your contributions are licensed under the MIT License
and that you will follow the [Code of Conduct](CODE_OF_CONDUCT.md).
