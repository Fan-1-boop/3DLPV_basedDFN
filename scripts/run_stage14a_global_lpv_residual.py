"""Run Stage 14A global LPV dynamic residual model identification."""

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

from p2d_soc.global_lpv_residual import (  # noqa: E402
    collect_stage12c_residual_traces,
    fit_global_lpv_residual_model,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage14a_global_lpv_residual.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--max-traces", type=int, default=None)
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
    if args.max_traces is not None:
        config["training_data"]["max_traces"] = int(args.max_traces)
    stage7_config = load_yaml(resolve(config["reference"]["stage7_config"]))
    traces = collect_stage12c_residual_traces(config=config, repo_root=REPO_ROOT)
    metadata = fit_global_lpv_residual_model(
        traces=traces,
        thermal_model_dir=resolve(config["input"]["thermal_lpv_model_dir"]),
        stage7_config=stage7_config,
        stage14_config=config,
        repo_root=REPO_ROOT,
    )
    print(json.dumps(metadata["output_files"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
