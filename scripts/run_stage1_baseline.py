"""Run stage 1 high-fidelity DFN/P2D baseline simulations."""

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pybamm
import yaml

from p2d_soc.baseline import (
    CURRENT_SIGN_CONVENTION,
    build_parameter_values,
    build_simulation,
    ensure_parent,
    fidelity_from_config,
    nominal_capacity_ah,
    solution_to_timeseries,
    validate_timeseries,
    voltage_limits,
)


DEFAULT_CONFIG = REPO_ROOT / "configs" / "stage1_baseline.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to the stage 1 baseline YAML config.",
    )
    parser.add_argument(
        "--protocol",
        choices=["cc", "pulse", "all"],
        default="all",
        help="Baseline protocol to run.",
    )
    parser.add_argument(
        "--fidelity",
        default="medium_high",
        help="Fidelity entry from the YAML config.",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def selected_protocols(protocol: str) -> list[str]:
    if protocol == "all":
        return ["cc", "pulse"]
    return [protocol]


def write_outputs(
    *,
    protocol: str,
    fidelity_name: str,
    config: dict,
    series: dict,
    metrics: dict,
    metadata: dict,
) -> tuple[Path, Path, Path]:
    output_config = config["output"]
    data_dir = REPO_ROOT / output_config["data_dir"]
    figure_dir = REPO_ROOT / output_config["figure_dir"]
    stem = f"stage1_{protocol}_{fidelity_name}"

    csv_path = data_dir / f"{stem}.csv"
    metadata_path = data_dir / f"{stem}_metadata.json"
    figure_path = figure_dir / f"{stem}.png"

    ensure_parent(csv_path)
    ensure_parent(metadata_path)
    ensure_parent(figure_path)

    frame = pd.DataFrame(series)
    frame.to_csv(csv_path, index=False)

    metadata = dict(metadata)
    metadata["validation_metrics"] = metrics
    metadata["output_files"] = {
        "csv": str(csv_path.relative_to(REPO_ROOT)),
        "metadata": str(metadata_path.relative_to(REPO_ROOT)),
        "figure": str(figure_path.relative_to(REPO_ROOT)),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    plot_baseline(series, protocol=protocol, figure_path=figure_path)
    return csv_path, metadata_path, figure_path


def plot_baseline(series: dict, *, protocol: str, figure_path: Path) -> None:
    time_h = series["time_h"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(time_h, series["voltage_v"], color="#1f77b4")
    axes[0].set_ylabel("Voltage [V]")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time_h, series["current_a"], color="#d62728")
    axes[1].set_ylabel("Current [A]")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(time_h, series["soc_coulomb_counted"], color="#2ca02c")
    axes[2].set_ylabel("SOC [-]")
    axes[2].set_xlabel("Time [h]")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"Stage 1 DFN/P2D baseline - {protocol}")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)


def run_protocol(protocol: str, fidelity_name: str, config: dict) -> dict:
    fidelity = fidelity_from_config(fidelity_name, config)
    protocol_config = config["protocols"][protocol]
    parameter_set = config["parameter_set"]
    model_options = config["model_options"]
    output_period = config["output"]["period"]
    initial_soc = float(protocol_config["initial_soc"])

    parameter_values = build_parameter_values(parameter_set)
    capacity_ah = nominal_capacity_ah(parameter_values)
    lower_voltage_v, upper_voltage_v = voltage_limits(parameter_values)

    simulation = build_simulation(
        parameter_set=parameter_set,
        model_options=model_options,
        fidelity=fidelity,
        experiment_steps=protocol_config["experiment"],
        output_period=output_period,
    )
    solution = simulation.solve(initial_soc=initial_soc)

    series = solution_to_timeseries(
        solution,
        initial_soc=initial_soc,
        nominal_capacity=capacity_ah,
    )
    metrics = validate_timeseries(
        series,
        protocol=protocol,
        lower_voltage_v=lower_voltage_v,
        upper_voltage_v=upper_voltage_v,
    )

    metadata = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "pybamm_version": pybamm.__version__,
        "model": "pybamm.lithium_ion.DFN",
        "model_role": "high_fidelity_baseline",
        "parameter_set": parameter_set,
        "model_options": model_options,
        "fidelity": {
            "name": fidelity.name,
            "var_pts": fidelity.var_pts,
            "solver": {
                "name": fidelity.solver_name,
                "rtol": fidelity.rtol,
                "atol": fidelity.atol,
            },
        },
        "protocol": protocol,
        "protocol_description": protocol_config["description"],
        "experiment_steps": protocol_config["experiment"],
        "initial_soc": initial_soc,
        "nominal_capacity_ah": capacity_ah,
        "voltage_limits_v": {
            "lower": lower_voltage_v,
            "upper": upper_voltage_v,
        },
        "current_sign_convention": CURRENT_SIGN_CONVENTION,
        "soc_definition": (
            "Coulomb counted from initial SOC using positive-current discharge convention."
        ),
        "output_period": output_period,
    }

    csv_path, metadata_path, figure_path = write_outputs(
        protocol=protocol,
        fidelity_name=fidelity_name,
        config=config,
        series=series,
        metrics=metrics,
        metadata=metadata,
    )

    return {
        "protocol": protocol,
        "csv": str(csv_path.relative_to(REPO_ROOT)),
        "metadata": str(metadata_path.relative_to(REPO_ROOT)),
        "figure": str(figure_path.relative_to(REPO_ROOT)),
        "metrics": metrics,
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)

    results = []
    for protocol in selected_protocols(args.protocol):
        print(f"Running stage 1 baseline: protocol={protocol}, fidelity={args.fidelity}")
        result = run_protocol(protocol, args.fidelity, config)
        results.append(result)
        print(
            f"Completed {protocol}: "
            f"duration={result['metrics']['duration_s']:.1f}s, "
            f"voltage=[{result['metrics']['voltage_min_v']:.4f}, "
            f"{result['metrics']['voltage_max_v']:.4f}] V"
        )

    print(json.dumps({"results": results}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
