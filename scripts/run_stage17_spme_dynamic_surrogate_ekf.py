"""Run Stage 17 SPMe dynamic-surrogate EKF benchmarks."""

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

from p2d_soc.stage17_spme_dynamic_surrogate_ekf import run_stage17  # noqa: E402


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage17_spme_dynamic_surrogate_ekf.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve(path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-set", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(resolve(args.config))
    result = run_stage17(
        config=config,
        repo_root=REPO_ROOT,
        run_set=args.run_set,
        force_train=args.force_train,
        write_figures=not args.no_figures,
        fail_fast=args.fail_fast,
    )
    import json

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
