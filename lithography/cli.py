"""Command-line interface.

Examples::

    python -m lithography simulate --config configs/duv.yaml
    python -m lithography optimize --config configs/ilt.yaml
    python -m lithography validate
    python -m lithography info
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _out_dir(args, cfg: dict) -> Path:
    if args.out:
        return Path(args.out)
    return Path(cfg.get("output", {}).get("dir", f"results/{cfg.get('name', 'run')}"))


def _print_summary(summary: dict) -> None:
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
        if isinstance(o, float):
            return round(o, 6)
        return o

    print(json.dumps(clean(summary), indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lithography", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, helptext in (
        ("simulate", "forward imaging, metrology and process window"),
        ("optimize", "baseline vs edge-based OPC vs ILT on one pattern"),
    ):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--config", required=True, help="YAML configuration file")
        p.add_argument("--out", help="output directory (default: output.dir in the config)")
        p.add_argument("--no-plots", action="store_true", help="skip PNG figures")
    sub.add_parser("validate", help="run the analytic validation suite")
    sub.add_parser("info", help="versions and environment")
    args = ap.parse_args(argv)

    if args.cmd == "info":
        from .io import run_metadata

        md = run_metadata()
        md.pop("config")
        print(json.dumps(md, indent=2))
        return 0
    if args.cmd == "validate":
        from .validation import run_validation

        rows = run_validation(lambda i, n, t: print(f"[{i + 1}/{n}] {t} ...", flush=True))
        bad = 0
        print()
        for r in rows:
            status = "SKIP" if r["passed"] is None else ("PASS" if r["passed"] else "FAIL")
            bad += r["passed"] is False
            meas = "n/a" if r["measured"] is None else f"{r['measured']:.3e}"
            print(f"{status}  {r['check']:<42s} {meas:>11s}  (tol {r['tolerance']:.0e})")
        print(f"\n{len(rows) - bad}/{len(rows)} checks passed or skipped")
        return 1 if bad else 0

    from .io import load_config

    cfg = load_config(args.config)
    out = _out_dir(args, cfg)
    if args.cmd == "simulate":
        from .simulate import run_simulation

        summary = run_simulation(cfg, out, plots=not args.no_plots)
    else:
        from .optimize import run_optimization

        summary = run_optimization(cfg, out, plots=not args.no_plots)
    _print_summary(summary)
    print(f"\nresults written to {out}/", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
