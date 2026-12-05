## Summary

## Validation
- [ ] `ruff check .` and `ruff format --check .` pass
- [ ] `pytest` passes (and `pytest -m e2e` for front-end changes)
- [ ] Physics changes: `lithography validate` passes and gradient checks (finite differences, torch) still pass
- [ ] New physics is tested against an analytic or independent result
- [ ] `CHANGELOG.md` updated
