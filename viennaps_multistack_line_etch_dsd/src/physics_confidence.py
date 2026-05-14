from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .io_utils import PROJECT_ROOT, load_yaml, write_json
except ImportError:  # pragma: no cover
    from io_utils import PROJECT_ROOT, load_yaml, write_json


DEFAULT_SCHEMA = PROJECT_ROOT / "config" / "physics_confidence_schema.yaml"
REQUIRED_FIELDS = {"physical_basis", "experimental_validation", "calibration_status", "extrapolation_risk", "notes"}


def load_confidence_schema(path: Path | str = DEFAULT_SCHEMA) -> dict[str, Any]:
    return load_yaml(path)


def default_physics_confidence(
    calibration_status: str = "prior",
    *,
    notes: list[str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    schema = load_confidence_schema()
    defaults = schema.get("defaults", {})
    status = str(calibration_status)
    record = dict(defaults.get(status, defaults.get("prior", {})))
    record["calibration_status"] = status if status in defaults else record.get("calibration_status", "prior")
    if notes:
        record["notes"] = list(notes)
    else:
        record["notes"] = list(record.get("notes", []))
    if overrides:
        record.update(overrides)
    return record


def confidence_from_quality(quality: str | None, *, notes: list[str] | None = None) -> dict[str, Any]:
    quality_text = str(quality or "placeholder").lower()
    if quality_text in {"measured_user", "measured", "user_measured"}:
        status = "measured"
    elif quality_text in {"fitted", "calibrated_fit"}:
        status = "fitted"
    elif quality_text in {"literature_numeric", "simulator_prior", "prior", "uncalibrated_prior"}:
        status = "prior"
    elif quality_text in {"srim", "trim", "crane", "lxcat", "offline_model", "imported_model"}:
        status = "imported_model"
    else:
        status = "placeholder"
    return default_physics_confidence(status, notes=notes)


def validate_physics_confidence(record: dict[str, Any], *, strict: bool = False) -> list[dict[str, Any]]:
    schema = load_confidence_schema()
    allowed = schema.get("allowed_values", {})
    issues: list[dict[str, Any]] = []
    missing = sorted(REQUIRED_FIELDS - set(record))
    for field in missing:
        issues.append({"severity": "error", "message": f"missing_field:{field}"})
    for field, allowed_values in allowed.items():
        if field in record and record[field] not in allowed_values:
            issues.append(
                {
                    "severity": "error",
                    "message": f"invalid_value:{field}:{record[field]}",
                    "allowed": list(allowed_values),
                }
            )
    if "notes" in record and not isinstance(record["notes"], list):
        issues.append({"severity": "error", "message": "notes_must_be_list"})
    if strict and any(issue["severity"] == "error" for issue in issues):
        raise ValueError(f"Invalid physics confidence record: {issues}")
    return issues


def attach_physics_confidence(
    payload: dict[str, Any],
    *,
    key: str = "physics_confidence",
    calibration_status: str = "prior",
    notes: list[str] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output = dict(payload)
    output[key] = default_physics_confidence(calibration_status, notes=notes, overrides=overrides)
    return output


def confidence_records_dataframe(records: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scope, record in records.items():
        rows.append(
            {
                "scope": scope,
                "physical_basis": record.get("physical_basis"),
                "experimental_validation": record.get("experimental_validation"),
                "calibration_status": record.get("calibration_status"),
                "extrapolation_risk": record.get("extrapolation_risk"),
                "notes": " | ".join(str(note) for note in record.get("notes", [])),
            }
        )
    return pd.DataFrame(rows)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate or print standard physics-confidence metadata.")
    parser.add_argument("--status", type=str, default="prior")
    parser.add_argument("--record-json", type=Path, default=None)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.record_json:
        record = json.loads(Path(args.record_json).read_text())
    else:
        record = default_physics_confidence(args.status)
    if args.validate:
        print(json.dumps(validate_physics_confidence(record), indent=2))
    else:
        print(json.dumps(record, indent=2))
    if args.output_json:
        write_json(record, args.output_json)


if __name__ == "__main__":
    main()
