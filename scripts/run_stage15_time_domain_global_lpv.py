"""Run Stage 15 fully time-domain global LPV voltage branch."""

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

from p2d_soc.global_time_domain_lpv import (  # noqa: E402
    run_stage15_time_domain_global_lpv,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage15_time_domain_global_lpv.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run-set", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve(path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> int:
    args = parse_args()
    config = load_yaml(resolve(args.config))
    stage10_config = load_yaml(resolve(config["reference"]["stage10_config"]))
    stage7_config = load_yaml(resolve(config["reference"]["stage7_config"]))
    metadata = run_stage15_time_domain_global_lpv(
        config=config,
        stage10_config=stage10_config,
        stage7_config=stage7_config,
        repo_root=REPO_ROOT,
        run_set=str(args.run_set),
        max_cases=args.max_cases,
        skip_generate=bool(args.skip_generate),
        skip_benchmark=bool(args.skip_benchmark),
    )
    print(json.dumps(metadata["output_files"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
