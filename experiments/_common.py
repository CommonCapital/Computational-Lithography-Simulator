"""Shared set-up for the experiments: the reference DUV model and small statistics helpers."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lithography.model import build  # noqa: E402

RESULTS = ROOT / "results"

# The 2D reference model: manual optics, dose anchored on 100 nm trenches.
BASE_CFG = {
    "grid": {"nx": 256, "ny": 256, "pixel": 5e-9},
    "optics": {"wavelength": 193e-9, "NA": 0.85},
    "source": {"kind": "disk", "sigma": 0.5, "step": 0.1},
    "imaging": {"kernel_tol": 3e-2},
    "resist": {"threshold": 0.5, "dose": "anchor"},
    "anchor": {"pattern": {"type": "anchor_trenches"}},
    "pattern": {"type": "anchor_trenches"},
}


def reference_setup(**over):
    cfg = {**BASE_CFG, **over}
    return build(cfg), cfg


def bootstrap_ci(x: np.ndarray, stat=np.median, n: int = 10000, seed: int = 0, alpha=0.05):
    """Percentile bootstrap confidence interval of ``stat(x)``."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return (
        float(stat(x)),
        float(np.quantile(boots, alpha / 2)),
        float(np.quantile(boots, 1 - alpha / 2)),
    )


class Log:
    """Timestamped progress printer (flushes, for background runs)."""

    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    def __call__(self, *msg) -> None:
        print(f"[{time.perf_counter() - self.t0:7.1f}s]", *msg, flush=True)
