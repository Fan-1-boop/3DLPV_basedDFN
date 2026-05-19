"""Run stage 6 LPV-vs-DFN time-domain validation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path


os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import yaml

from p2d_soc.time_domain_validation import (
    run_validation_profile,
    write_summary_reports,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage6_time_domain_validation.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--profile", default="all")
    parser.add_argument("--fidelity", default="medium_high")
    parser.add_argument("--solver", default=None)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def selected_profiles(profile: str, config: dict) -> list[str]:
    if profile == "all":
        return list(config["profiles"].keys())
    if profile not in config["profiles"]:
        raise KeyError(f"Unknown profile {profile!r}")
    return [profile]


def write_failure_metadata(
    *,
    profile_name: str,
    fidelity_name: str,
    error: BaseException,
    config: dict,
) -> dict:
    report_dir = REPO_ROOT / config["output"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = report_dir / f"{profile_name}_{fidelity_name}_metadata.json"
    metadata = {
        "success": False,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "profile": profile_name,
        "fidelity": fidelity_name,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "output_files": {
            "metadata_json": str(metadata_path.relative_to(REPO_ROOT)),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "profile": profile_name,
        "success": False,
        "fidelity": fidelity_name,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "metadata_json": str(metadata_path.relative_to(REPO_ROOT)),
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    solver_name = args.solver or str(config["solver"]["default"])

    rows = []
    results = []
    for profile_name in selected_profiles(args.profile, config):
        print(
            "Running stage 6 validation: "
            f"profile={profile_name}, fidelity={args.fidelity}, solver={solver_name}"
        )
        try:
            row = run_validation_profile(
                profile_name=profile_name,
                config=config,
                repo_root=REPO_ROOT,
                fidelity_name=args.fidelity,
                solver_name=solver_name,
            )
            rows.append(row)
            if isinstance(row, list):
                main_row = row[0]
            else:
                main_row = row
            results.append(
                {
                    "profile": profile_name,
                    "success": bool(main_row["success"]),
                    "metadata": main_row.get("metadata_json"),
                    "voltage_limit_event_hit": main_row.get("voltage_limit_event_hit"),
                    "timebase_aligned": main_row.get("timebase_aligned"),
                }
            )
            print(
                "Completed: "
                f"success={main_row['success']}, "
                f"event={main_row.get('voltage_limit_event_hit')}, "
                f"aligned={main_row.get('timebase_aligned')}"
            )
        except Exception as exc:
            failure = write_failure_metadata(
                profile_name=profile_name,
                fidelity_name=args.fidelity,
                error=exc,
                config=config,
            )
            rows.append(failure)
            results.append(failure)
            print(f"Failed: {type(exc).__name__}: {exc}")
            if args.fail_fast:
                raise

    csv_path, json_path = write_summary_reports(rows=rows, config=config, repo_root=REPO_ROOT)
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
