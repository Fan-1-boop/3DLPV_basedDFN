"""Run stage 11 thermal frequency-response grids by temperature layer."""

from __future__ import annotations

import argparse
import copy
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

from p2d_soc.frequency_response import run_frequency_response_workpoint


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage11_thermal_frequency_response.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--temperature-c", default="all")
    parser.add_argument("--soc", type=float, action="append")
    parser.add_argument("--crate", type=float, action="append")
    parser.add_argument("--fidelity", default="smoke")
    parser.add_argument("--frequency-profile", default="smoke")
    parser.add_argument("--solver", default=None)
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument("--skip-lockin", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--require-lockin-pass", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def selected_temperatures(value: str, config: dict) -> list[float]:
    if value == "all":
        return [float(item) for item in config["temperatures_c"]]
    return [float(value)]


def selected_values(values: list[float] | None, configured: list[float]) -> list[float]:
    return [float(item) for item in (configured if values is None else values)]


def temperature_token_from_c(temperature_c: float) -> str:
    temperature_k = float(temperature_c) + 273.15
    return f"temp_{temperature_k:.2f}".replace(".", "p")


def stage3_config_for_temperature(
    *,
    stage11_config: dict,
    base_stage3: dict,
    temperature_c: float,
) -> dict:
    config = copy.deepcopy(base_stage3)
    config["parameter_set"] = str(stage11_config.get("parameter_set", config["parameter_set"]))
    config["model_options"] = dict(stage11_config["model_options"])
    for section in ("workpoint", "frequency_profiles", "lockin_validation", "events"):
        if section in stage11_config:
            config[section] = {**config.get(section, {}), **stage11_config[section]}
    temperature_k = float(temperature_c) + 273.15
    config["thermal"] = {
        "temperature_k": temperature_k,
        "temperature_source": "stage11_temperature_grid",
    }
    token = temperature_token_from_c(temperature_c)
    config["output"] = dict(config["output"])
    config["output"]["model_dir"] = str(
        Path(stage11_config["output"]["model_root_dir"]) / token
    )
    config["output"]["data_dir"] = str(
        Path(stage11_config["output"]["data_root_dir"]) / token
    )
    return config


def write_failure_metadata(
    *,
    output_dir: Path,
    soc: float,
    c_rate: float,
    temperature_c: float,
    error: BaseException,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"
    metadata = {
        "success": False,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "soc": float(soc),
        "c_rate": float(c_rate),
        "temperature_c": float(temperature_c),
        "temperature_k": float(temperature_c) + 273.15,
        "error_type": type(error).__name__,
        "error_message": str(error),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "metadata_path": str(metadata_path.relative_to(REPO_ROOT)),
        "success": False,
        "error_type": type(error).__name__,
        "error_message": str(error),
    }


def existing_success_matches(
    *,
    metadata_path: Path,
    fidelity_name: str,
    frequency_profile_name: str,
    require_lockin_pass: bool,
) -> bool:
    if not metadata_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if not bool(
        metadata.get("success")
        and metadata.get("fidelity", {}).get("name") == fidelity_name
        and metadata.get("frequency_profile") == frequency_profile_name
    ):
        return False
    if require_lockin_pass:
        lockin = metadata.get("lockin_validation") or {}
        if lockin.get("selected_for_lockin") and lockin.get("passed") is False:
            return False
    return True


def required_lockin_failed(metadata: dict, require_lockin_pass: bool) -> bool:
    if not require_lockin_pass:
        return False
    lockin = metadata.get("lockin_validation") or {}
    return bool(lockin.get("selected_for_lockin") and lockin.get("passed") is False)


def main() -> int:
    args = parse_args()
    stage11_config = load_yaml(args.config)
    base_stage3 = load_yaml(REPO_ROOT / stage11_config["base_stage3_config"])
    solver_name = args.solver or str(base_stage3["solver"]["default"])

    results = []
    attempted = 0
    for temperature_c in selected_temperatures(args.temperature_c, stage11_config):
        config = stage3_config_for_temperature(
            stage11_config=stage11_config,
            base_stage3=base_stage3,
            temperature_c=temperature_c,
        )
        for soc in selected_values(args.soc, base_stage3["grid"]["soc_points"]):
            for c_rate in selected_values(args.crate, base_stage3["grid"]["c_rates"]):
                if args.max_points is not None and attempted >= args.max_points:
                    break
                attempted += 1
                print(
                    "Running stage 11 thermal frequency response: "
                    f"T={temperature_c:.1f} C, SOC={soc:.2f}, C-rate={c_rate:+.1f}"
                )
                try:
                    from p2d_soc.frequency_response import workpoint_dir_name

                    soc_dir, crate_dir = workpoint_dir_name(float(soc), float(c_rate))
                    metadata_path = (
                        REPO_ROOT
                        / config["output"]["model_dir"]
                        / soc_dir
                        / crate_dir
                        / "metadata.json"
                    )
                    if args.skip_existing and existing_success_matches(
                        metadata_path=metadata_path,
                        fidelity_name=args.fidelity,
                        frequency_profile_name=args.frequency_profile,
                        require_lockin_pass=args.require_lockin_pass,
                    ):
                        print(f"Skipping existing successful workpoint: {metadata_path}")
                        results.append(
                            {
                                "temperature_c": float(temperature_c),
                                "temperature_k": float(temperature_c) + 273.15,
                                "soc": float(soc),
                                "c_rate": float(c_rate),
                                "success": True,
                                "skipped_existing": True,
                                "metadata": str(metadata_path.relative_to(REPO_ROOT)),
                            }
                        )
                        continue
                    metadata = run_frequency_response_workpoint(
                        config=config,
                        soc=float(soc),
                        c_rate=float(c_rate),
                        fidelity_name=args.fidelity,
                        frequency_profile_name=args.frequency_profile,
                        solver_name=solver_name,
                        repo_root=REPO_ROOT,
                        run_lockin=not args.skip_lockin,
                    )
                    lockin_failed = required_lockin_failed(
                        metadata,
                        args.require_lockin_pass,
                    )
                    results.append(
                        {
                            "temperature_c": float(temperature_c),
                            "temperature_k": float(temperature_c) + 273.15,
                            "soc": float(soc),
                            "c_rate": float(c_rate),
                            "success": not lockin_failed,
                            "lockin_status": (
                                (metadata.get("lockin_validation") or {}).get("status")
                            ),
                            "metadata": metadata["output_files"]["metadata_json"],
                        }
                    )
                    if lockin_failed:
                        print(
                            "Failed required lock-in validation: "
                            f"T={temperature_c:.1f} C, SOC={soc:.2f}, "
                            f"C-rate={c_rate:+.1f}"
                        )
                        if args.fail_fast:
                            print(json.dumps({"results": results}, indent=2, ensure_ascii=False))
                            return 1
                except Exception as exc:
                    from p2d_soc.frequency_response import workpoint_dir_name

                    soc_dir, crate_dir = workpoint_dir_name(float(soc), float(c_rate))
                    output_dir = REPO_ROOT / config["output"]["model_dir"] / soc_dir / crate_dir
                    failure = write_failure_metadata(
                        output_dir=output_dir,
                        soc=float(soc),
                        c_rate=float(c_rate),
                        temperature_c=float(temperature_c),
                        error=exc,
                    )
                    results.append(failure)
                    print(f"Failed: {type(exc).__name__}: {exc}")
                    if args.fail_fast:
                        raise
            if args.max_points is not None and attempted >= args.max_points:
                break
    print(json.dumps({"results": results}, indent=2, ensure_ascii=False))
    return 0 if all(item.get("success") for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
