"""Run stage 4 Loewner ROM generation for frequency-response work points."""

from __future__ import annotations

import argparse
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


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage4_loewner.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--soc", type=float, action="append")
    parser.add_argument("--crate", type=float, action="append")
    parser.add_argument("--order", type=int, default=None)
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def selected(workpoint, soc_values, c_rate_values) -> bool:
    if soc_values is not None and not any(abs(workpoint.soc - item) <= 1.0e-9 for item in soc_values):
        return False
    if c_rate_values is not None and not any(abs(workpoint.c_rate - item) <= 1.0e-9 for item in c_rate_values):
        return False
    return True


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    if args.order is not None:
        config = dict(config)
        config["loewner"] = dict(config["loewner"])
        config["loewner"]["export_order"] = int(args.order)
        if int(args.order) not in config["loewner"]["scan_orders"]:
            config["loewner"]["scan_orders"] = sorted(
                set([*config["loewner"]["scan_orders"], int(args.order)])
            )

    metadata_paths = discover_workpoints(config, REPO_ROOT)
    rows = []
    results = []
    attempted = 0
    for metadata_path in metadata_paths:
        try:
            workpoint = load_workpoint(metadata_path, config)
            if not selected(workpoint, args.soc, args.crate):
                continue
            if args.max_points is not None and attempted >= args.max_points:
                break
            attempted += 1
            print(
                "Running stage 4 Loewner: "
                f"SOC={workpoint.soc:.2f}, C-rate={workpoint.c_rate:+.1f}"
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
            rows.append(row)
            results.append(
                {
                    "soc": workpoint.soc,
                    "c_rate": workpoint.c_rate,
                    "success": True,
                    "metadata": metadata["output_files"]["metadata_json"],
                    "fit_max_rel_error": row["fit_max_rel_error"],
                    "fit_mean_rel_error": row["fit_mean_rel_error"],
                    "passed_thresholds": row["passed_thresholds"],
                }
            )
            print(
                "Completed: "
                f"fit_max={row['fit_max_rel_error']:.4g}, "
                f"fit_mean={row['fit_mean_rel_error']:.4g}, "
                f"passed={row['passed_thresholds']}"
            )
        except Exception as exc:
            result = {
                "metadata_path": str(metadata_path.relative_to(REPO_ROOT)),
                "success": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
            results.append(result)
            print(f"Failed: {type(exc).__name__}: {exc}")
            if args.fail_fast:
                raise

    csv_path, json_path = write_reports(rows=rows, config=config, repo_root=REPO_ROOT)
    print(
        json.dumps(
            {
                "results": results,
                "summary_csv": str(csv_path.relative_to(REPO_ROOT)),
                "summary_json": str(json_path.relative_to(REPO_ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    failed = [item for item in results if not item.get("success")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

