"""Run stage 11 Loewner ROM generation for thermal frequency-response layers."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path


os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import yaml

from p2d_soc.loewner import (
    discover_workpoints,
    fit_workpoint,
    load_workpoint,
    summary_row,
    write_reports,
    write_rom_outputs,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage11_thermal_loewner.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--temperature-c", default="all")
    parser.add_argument("--soc", type=float, action="append")
    parser.add_argument("--crate", type=float, action="append")
    parser.add_argument("--fidelity", default=None)
    parser.add_argument("--frequency-profile", default=None)
    parser.add_argument("--order", type=int, default=None)
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def temperature_token_from_c(temperature_c: float) -> str:
    return f"temp_{float(temperature_c) + 273.15:.2f}".replace(".", "p")


def selected_temperatures(value: str, config: dict) -> list[float]:
    if value == "all":
        return [float(item) for item in config["temperatures_c"]]
    return [float(value)]


def selected(workpoint, soc_values, c_rate_values) -> bool:
    if soc_values is not None and not any(abs(workpoint.soc - item) <= 1.0e-9 for item in soc_values):
        return False
    if c_rate_values is not None and not any(abs(workpoint.c_rate - item) <= 1.0e-9 for item in c_rate_values):
        return False
    return True


def metadata_selected(metadata_path: Path, soc_values, c_rate_values) -> bool:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    workpoint = metadata.get("workpoint") or {}
    soc = workpoint.get("soc")
    c_rate = workpoint.get("c_rate")
    if soc is None or c_rate is None:
        return True
    if soc_values is not None and not any(abs(float(soc) - item) <= 1.0e-9 for item in soc_values):
        return False
    if c_rate_values is not None and not any(abs(float(c_rate) - item) <= 1.0e-9 for item in c_rate_values):
        return False
    return True


def stage4_config_for_temperature(
    *,
    stage11_config: dict,
    base_stage4: dict,
    temperature_c: float,
    fidelity_name: str | None,
    frequency_profile_name: str | None,
    order: int | None,
) -> dict:
    config = copy.deepcopy(base_stage4)
    token = temperature_token_from_c(temperature_c)
    config["input"] = dict(config["input"])
    config["output"] = dict(config["output"])
    config["input"]["frequency_response_dir"] = str(
        Path(stage11_config["input"]["frequency_response_root_dir"]) / token
    )
    config["output"]["rom_dir"] = str(
        Path(stage11_config["output"]["rom_root_dir"]) / token
    )
    config["output"]["report_dir"] = str(
        Path(stage11_config["output"]["report_root_dir"]) / token
    )
    for section in ("loewner", "stability", "quality_thresholds"):
        if section in stage11_config:
            config[section] = {**config.get(section, {}), **stage11_config[section]}
    if fidelity_name is not None:
        config["input"]["required_fidelity"] = str(fidelity_name)
    if frequency_profile_name is not None:
        config["input"]["required_frequency_profile"] = str(frequency_profile_name)
    if order is not None:
        config["loewner"] = dict(config["loewner"])
        config["loewner"]["export_order"] = int(order)
        config["loewner"]["scan_orders"] = [int(order)]
    return config


def main() -> int:
    args = parse_args()
    stage11_config = load_yaml(args.config)
    base_stage4 = load_yaml(REPO_ROOT / stage11_config["base_stage4_config"])

    all_results = []
    for temperature_c in selected_temperatures(args.temperature_c, stage11_config):
        config = stage4_config_for_temperature(
            stage11_config=stage11_config,
            base_stage4=base_stage4,
            temperature_c=temperature_c,
            fidelity_name=args.fidelity,
            frequency_profile_name=args.frequency_profile,
            order=args.order,
        )
        rows = []
        results = []
        attempted = 0
        for metadata_path in discover_workpoints(config, REPO_ROOT):
            try:
                if not metadata_selected(metadata_path, args.soc, args.crate):
                    continue
                workpoint = load_workpoint(metadata_path, config)
                if not selected(workpoint, args.soc, args.crate):
                    continue
                if args.max_points is not None and attempted >= args.max_points:
                    break
                attempted += 1
                print(
                    "Running stage 11 thermal Loewner: "
                    f"T={temperature_c:.1f} C, SOC={workpoint.soc:.2f}, "
                    f"C-rate={workpoint.c_rate:+.1f}"
                )
                fit, scan_rows = fit_workpoint(workpoint, config)
                metadata = write_rom_outputs(
                    workpoint=workpoint,
                    fit=fit,
                    scan_rows=scan_rows,
                    config=config,
                    repo_root=REPO_ROOT,
                )
                row = summary_row(workpoint, metadata)
                row["temperature_c"] = float(temperature_c)
                row["temperature_k"] = float(temperature_c) + 273.15
                rows.append(row)
                results.append(
                    {
                        "temperature_c": float(temperature_c),
                        "soc": workpoint.soc,
                        "c_rate": workpoint.c_rate,
                        "success": True,
                        "metadata": metadata["output_files"]["metadata_json"],
                        "passed_thresholds": row["passed_thresholds"],
                    }
                )
            except Exception as exc:
                result = {
                    "temperature_c": float(temperature_c),
                    "metadata_path": str(metadata_path.relative_to(REPO_ROOT)),
                    "success": False,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
                results.append(result)
                print(f"Failed: {type(exc).__name__}: {exc}")
                if args.fail_fast:
                    raise
        if rows:
            csv_path, json_path = write_reports(rows=rows, config=config, repo_root=REPO_ROOT)
        else:
            csv_path = json_path = None
        all_results.append(
            {
                "temperature_c": float(temperature_c),
                "results": results,
                "summary_csv": None if csv_path is None else str(csv_path.relative_to(REPO_ROOT)),
                "summary_json": None if json_path is None else str(json_path.relative_to(REPO_ROOT)),
            }
        )
    print(json.dumps({"temperature_layers": all_results}, indent=2, ensure_ascii=False))
    failed = [
        item
        for layer in all_results
        for item in layer["results"]
        if not item.get("success")
    ]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
