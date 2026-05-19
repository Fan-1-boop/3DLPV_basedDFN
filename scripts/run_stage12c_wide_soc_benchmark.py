"""Run Stage 12C wide-operating-condition SOC benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from p2d_soc.stage12c_wide_soc_benchmark import (  # noqa: E402
    build_benchmark_cases,
    run_wide_benchmark,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage12c_wide_soc_benchmark.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve(path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-set", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--suite", default="all")
    parser.add_argument("--profile", default="all")
    parser.add_argument("--temperature-c", default="all")
    parser.add_argument("--fidelity", default=None)
    parser.add_argument("--solver", default=None)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--force-recalibration", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(resolve(args.config))
    stage10_config = load_yaml(resolve(config["reference"]["stage10_config"]))
    stage7_config = load_yaml(resolve(config["reference"]["stage7_config"]))
    cases = build_benchmark_cases(
        config=config,
        run_set=args.run_set,
        suite=args.suite,
        profile=args.profile,
        temperature_c=args.temperature_c,
        fidelity_override=args.fidelity,
        solver_override=args.solver,
    )
    result = run_wide_benchmark(
        cases=cases,
        config=config,
        stage10_config=stage10_config,
        stage7_config=stage7_config,
        repo_root=REPO_ROOT,
        run_set=args.run_set,
        write_trace=not args.no_trace,
        write_figures=not args.no_figures,
        force_recalibration=args.force_recalibration,
        fail_fast=args.fail_fast,
    )
    import json

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
