"""Run Stage 12D thermal SOC observer parameter optimization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p2d_soc.stage12d_observer_parameter_optimization import (  # noqa: E402
    run_stage12d,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage12d_observer_parameter_optimization.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=["baseline", "optimize"], default="optimize")
    parser.add_argument("--run-set", choices=["full"], default="full")
    parser.add_argument("--suite", default="all")
    parser.add_argument("--profile", default="all")
    parser.add_argument("--n-trials", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(resolve(args.config))
    result = run_stage12d(
        config=config,
        repo_root=REPO_ROOT,
        mode=args.mode,
        run_set=args.run_set,
        suite=args.suite,
        profile=args.profile,
        n_trials=int(args.n_trials),
        resume=bool(args.resume),
        fail_fast=bool(args.fail_fast),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
