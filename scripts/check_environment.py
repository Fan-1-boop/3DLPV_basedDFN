"""Stage 0 environment validation."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import sys


os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")


REQUIRED_PACKAGES = [
    ("pybamm", "pybamm"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("control", "control"),
    ("matplotlib", "matplotlib"),
    ("pandas", "pandas"),
    ("yaml", "PyYAML"),
]


def package_version(distribution_name: str) -> str:
    """Return package version from importlib metadata."""

    return importlib.metadata.version(distribution_name)


def main() -> int:
    print("Stage 0 environment check")
    print(f"Python: {sys.version.split()[0]}")

    imported = {}
    for import_name, distribution_name in REQUIRED_PACKAGES:
        module = importlib.import_module(import_name)
        imported[import_name] = module
        print(f"{distribution_name}: {package_version(distribution_name)}")

    pybamm = imported["pybamm"]
    parameter_values = pybamm.ParameterValues("Chen2020")
    model = pybamm.lithium_ion.DFN(options={"thermal": "isothermal"})

    print(f"Chen2020 nominal capacity [A.h]: {parameter_values['Nominal cell capacity [A.h]']}")
    print(f"Chen2020 lower voltage cut-off [V]: {parameter_values['Lower voltage cut-off [V]']}")
    print(f"Chen2020 upper voltage cut-off [V]: {parameter_values['Upper voltage cut-off [V]']}")
    print(f"Model: {model.name}")
    print("Environment check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
