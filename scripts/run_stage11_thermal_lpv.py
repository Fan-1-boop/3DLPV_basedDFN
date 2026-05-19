"""Build and validate the stage 11 temperature-scheduled LPV voltage model."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import yaml

from p2d_soc.thermal_lpv import (
    load_thermal_lpv_grid_data,
    load_thermal_lpv_model,
    validate_thermal_lpv_model,
    write_thermal_lpv_outputs,
    write_thermal_lpv_reports,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage11_thermal_lpv.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dt-s", type=float, default=None)
    parser.add_argument("--skip-validation", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    if args.dt_s is not None:
        config = dict(config)
        config["discretization"] = dict(config["discretization"])
        config["discretization"]["dt_s"] = float(args.dt_s)

    print("Loading thermal local Loewner ROM grid...")
    grid_data = load_thermal_lpv_grid_data(config, REPO_ROOT)
    print(
        "Building thermal LPV output-blending model: "
        f"{grid_data.temperature_grid_k.size} temperature points x "
        f"{grid_data.soc_grid.size} SOC points x "
        f"{grid_data.c_rate_grid.size} C-rate points"
    )
    metadata = write_thermal_lpv_outputs(
        grid_data=grid_data,
        config=config,
        repo_root=REPO_ROOT,
    )

    validation = None
    csv_path = None
    json_path = None
    if not args.skip_validation:
        print("Running stage 11 thermal LPV validation checks...")
        model = load_thermal_lpv_model(REPO_ROOT / config["output"]["model_dir"])
        validation = validate_thermal_lpv_model(
            model=model,
            grid_data=grid_data,
            config=config,
        )
        csv_path, json_path = write_thermal_lpv_reports(
            validation=validation,
            metadata=metadata,
            config=config,
            repo_root=REPO_ROOT,
        )
        print(f"Validation passed: {validation['passed']}")

    print(
        json.dumps(
            {
                "model_npz": metadata["output_files"]["model_npz"],
                "metadata_json": metadata["output_files"]["metadata_json"],
                "model_py": metadata["output_files"]["model_py"],
                "summary_csv": None
                if csv_path is None
                else str(csv_path.relative_to(REPO_ROOT)),
                "summary_json": None
                if json_path is None
                else str(json_path.relative_to(REPO_ROOT)),
                "validation_passed": None if validation is None else validation["passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if validation is None or validation["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
