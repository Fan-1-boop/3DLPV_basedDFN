"""Run stage 3 DFN/P2D numerical frequency-response extraction."""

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

import pybamm
import yaml

from p2d_soc.frequency_response import (
    run_frequency_response_workpoint,
    write_failure_metadata,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage3_frequency_response.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to the stage 3 frequency-response YAML config.",
    )
    parser.add_argument(
        "--soc",
        type=float,
        action="append",
        help="SOC work point to run. May be supplied multiple times.",
    )
    parser.add_argument(
        "--crate",
        type=float,
        action="append",
        help="C-rate work point to run. May be supplied multiple times.",
    )
    parser.add_argument(
        "--fidelity",
        default="medium_high",
        help="Fidelity entry from the YAML config.",
    )
    parser.add_argument(
        "--frequency-profile",
        default="default",
        help="Frequency profile entry from the YAML config.",
    )
    parser.add_argument(
        "--solver",
        choices=["casadi", "idaklu"],
        default=None,
        help="Solver override. Defaults to config solver.default.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Stop after this many selected work points.",
    )
    parser.add_argument(
        "--skip-lockin",
        action="store_true",
        help="Skip lock-in validation metadata for this run.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Raise immediately on the first failed work point.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def selected_values(config_values: list[float], requested: list[float] | None) -> list[float]:
    if requested is None:
        return [float(value) for value in config_values]
    selected = []
    for value in requested:
        matches = [item for item in config_values if abs(float(item) - value) <= 1.0e-9]
        selected.append(float(matches[0]) if matches else float(value))
    return selected


def main() -> int:
    args = parse_args()
    pybamm.set_logging_level("NOTICE")
    config = load_config(args.config)

    solver_name = args.solver or str(config["solver"]["default"])
    soc_values = selected_values(config["grid"]["soc_points"], args.soc)
    c_rate_values = selected_values(config["grid"]["c_rates"], args.crate)

    results = []
    attempted = 0
    for soc in soc_values:
        for c_rate in c_rate_values:
            if args.max_points is not None and attempted >= args.max_points:
                break
            attempted += 1
            print(
                "Running stage 3 frequency response: "
                f"SOC={soc:.2f}, C-rate={c_rate:.1f}, "
                f"fidelity={args.fidelity}, profile={args.frequency_profile}"
            )
            try:
                metadata = run_frequency_response_workpoint(
                    config=config,
                    soc=soc,
                    c_rate=c_rate,
                    fidelity_name=args.fidelity,
                    frequency_profile_name=args.frequency_profile,
                    solver_name=solver_name,
                    repo_root=REPO_ROOT,
                    run_lockin=not args.skip_lockin,
                )
                result = {
                    "soc": soc,
                    "c_rate": c_rate,
                    "success": True,
                    "metadata": metadata["output_files"]["metadata_json"],
                    "response": metadata["output_files"]["response_npz"],
                    "model": metadata["output_files"]["model_py"],
                    "effective_f_min_hz": metadata["frequency_plan"][
                        "effective_f_min_hz"
                    ],
                    "duration_s": metadata["frequency_plan"]["duration_s"],
                }
                print(
                    "Completed: "
                    f"effective_f_min={result['effective_f_min_hz']:.6g} Hz, "
                    f"duration={result['duration_s']:.2f} s"
                )
            except Exception as exc:
                metadata_path = write_failure_metadata(
                    config=config,
                    repo_root=REPO_ROOT,
                    soc=soc,
                    c_rate=c_rate,
                    error=exc,
                    fidelity_name=args.fidelity,
                    frequency_profile_name=args.frequency_profile,
                    solver_name=solver_name,
                )
                result = {
                    "soc": soc,
                    "c_rate": c_rate,
                    "success": False,
                    "metadata": str(metadata_path.relative_to(REPO_ROOT)),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                }
                print(
                    "Failed: "
                    f"SOC={soc:.2f}, C-rate={c_rate:.1f}, "
                    f"{type(exc).__name__}: {exc}"
                )
                if args.fail_fast:
                    raise
            results.append(result)
        if args.max_points is not None and attempted >= args.max_points:
            break

    print(json.dumps({"results": results}, indent=2, ensure_ascii=False))
    return 0 if all(result["success"] for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
