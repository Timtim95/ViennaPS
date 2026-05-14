from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

try:  # Allow both `python -m src.material_database` and direct script execution.
    from .io_utils import PROJECT_ROOT, load_yaml, save_dataframe, write_json
except ImportError:  # pragma: no cover - direct script path
    from io_utils import PROJECT_ROOT, load_yaml, save_dataframe, write_json


DEFAULT_DATABASE = PROJECT_ROOT / "config" / "material_database.yaml"


@dataclass(frozen=True)
class MaterialRecord:
    name: str
    display_name: str
    native_viennaps_material: str | None
    roles: tuple[str, ...]
    composition: dict[str, Any]
    density_g_cm3: float | None
    density_quality: str
    fluorocarbon_native_parameters: dict[str, Any]
    sputter: dict[str, Any]
    chemistry_priors: dict[str, Any]
    physics_confidence: dict[str, Any]

    @property
    def srim_curve_id(self) -> str | None:
        curve_id = self.sputter.get("srim_curve_id")
        return str(curve_id) if curve_id else None

    @property
    def has_native_fluorocarbon_params(self) -> bool:
        params = self.fluorocarbon_native_parameters
        return any(value is not None for key, value in params.items() if key != "quality")


def load_material_database(path: Path | str = DEFAULT_DATABASE) -> dict[str, Any]:
    database = load_yaml(path)
    if "materials" not in database or not isinstance(database["materials"], dict):
        raise ValueError(f"Material database is missing a `materials` mapping: {path}")
    return database


def material_record(database: dict[str, Any], material_name: str) -> MaterialRecord:
    materials = database.get("materials", {})
    if material_name not in materials:
        aliases = {name.lower(): name for name in materials}
        resolved = aliases.get(material_name.lower())
        if resolved is None:
            raise KeyError(f"Unknown material `{material_name}`. Available: {', '.join(sorted(materials))}")
        material_name = resolved

    raw = materials[material_name]
    density_block = raw.get("density_g_cm3") or {}
    return MaterialRecord(
        name=material_name,
        display_name=str(raw.get("display_name", material_name)),
        native_viennaps_material=raw.get("native_viennaps_material"),
        roles=tuple(raw.get("roles", [])),
        composition=dict(raw.get("composition", {})),
        density_g_cm3=_optional_float(density_block.get("value")),
        density_quality=str(density_block.get("quality", "unknown")),
        fluorocarbon_native_parameters=dict(raw.get("fluorocarbon_native_parameters", {})),
        sputter=dict(raw.get("sputter", {})),
        chemistry_priors=dict(raw.get("chemistry_priors", {})),
        physics_confidence=dict(raw.get("physics_confidence", {})),
    )


def material_records(database: dict[str, Any]) -> list[MaterialRecord]:
    return [material_record(database, name) for name in sorted(database.get("materials", {}))]


def validate_material_database(database: dict[str, Any]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for record in material_records(database):
        if not record.native_viennaps_material:
            issues.append(_issue(record.name, "missing_native_viennaps_material", "warning"))
        if record.density_g_cm3 is None:
            issues.append(_issue(record.name, "missing_density_g_cm3", "warning"))
        if not record.composition.get("elements"):
            issues.append(_issue(record.name, "missing_composition_elements", "warning"))
        if not record.srim_curve_id:
            issues.append(_issue(record.name, "missing_srim_curve_id", "warning"))
        if record.sputter.get("quality") == "placeholder":
            issues.append(_issue(record.name, "sputter_data_placeholder", "info"))
        if not record.chemistry_priors:
            issues.append(_issue(record.name, "missing_chemistry_priors", "warning"))
        if not record.physics_confidence:
            issues.append(_issue(record.name, "missing_physics_confidence", "info"))
    return issues


def material_summary_dataframe(database: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in material_records(database):
        rows.append(
            {
                "material": record.name,
                "display_name": record.display_name,
                "native_viennaps_material": record.native_viennaps_material,
                "roles": ";".join(record.roles),
                "density_g_cm3": record.density_g_cm3,
                "density_quality": record.density_quality,
                "srim_curve_id": record.srim_curve_id,
                "sputter_quality": record.sputter.get("quality"),
                "has_native_fluorocarbon_params": record.has_native_fluorocarbon_params,
                "fluorine_reactivity": record.chemistry_priors.get("fluorine_reactivity"),
                "polymer_sticking_tendency": record.chemistry_priors.get("polymer_sticking_tendency"),
                "physical_basis": record.physics_confidence.get("physical_basis"),
                "experimental_validation": record.physics_confidence.get("experimental_validation"),
                "calibration_status": record.physics_confidence.get("calibration_status"),
                "extrapolation_risk": record.physics_confidence.get("extrapolation_risk"),
            }
        )
    return pd.DataFrame(rows)


def native_fluorocarbon_parameter_overrides(
    database: dict[str, Any],
    material_names: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Return numeric native ViennaPS fluorocarbon parameters by material.

    The output intentionally excludes null placeholders and metadata fields.
    It is safe to merge into an existing native config, but it is not a
    substitute for measured calibration.
    """

    selected = material_names or sorted(database.get("materials", {}))
    overrides: dict[str, dict[str, float]] = {}
    for name in selected:
        record = material_record(database, name)
        numeric: dict[str, float] = {}
        for key, value in record.fluorocarbon_native_parameters.items():
            if key in {"quality", "note"} or value is None:
                continue
            try:
                numeric[key] = float(value)
            except (TypeError, ValueError):
                continue
        if numeric:
            overrides[record.name] = numeric
    return overrides


def _issue(material: str, message: str, severity: str) -> dict[str, Any]:
    return {"material": material, "severity": severity, "message": message}


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect and validate the traceable material physics database.")
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--summary", action="store_true", help="Print a material summary table.")
    parser.add_argument("--validate", action="store_true", help="Print validation issues.")
    parser.add_argument("--material", type=str, default=None, help="Print one material record as JSON.")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional path for summary CSV.")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path for validation/material JSON.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    database = load_material_database(args.database)
    payload: Any = None

    if args.material:
        payload = material_record(database, args.material).__dict__
        print(json.dumps(payload, indent=2))
    if args.summary:
        summary = material_summary_dataframe(database)
        print(summary.to_string(index=False))
        if args.output_csv:
            save_dataframe(summary, args.output_csv)
    if args.validate:
        payload = validate_material_database(database)
        print(json.dumps(payload, indent=2))
    if args.output_json and payload is not None:
        write_json(payload, args.output_json)
    if not any([args.material, args.summary, args.validate]):
        print(f"Loaded {len(database['materials'])} materials from {Path(args.database).resolve()}")


if __name__ == "__main__":
    main()
