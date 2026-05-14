from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .io_utils import PROJECT_ROOT, load_yaml, write_json, write_yaml
    from .physics_confidence import default_physics_confidence, validate_physics_confidence
except ImportError:  # pragma: no cover
    from io_utils import PROJECT_ROOT, load_yaml, write_json, write_yaml
    from physics_confidence import default_physics_confidence, validate_physics_confidence


DEFAULT_SCHEMA = PROJECT_ROOT / "config" / "offline_chemistry_schema.yaml"


def load_offline_chemistry_schema(path: Path | str = DEFAULT_SCHEMA) -> dict[str, Any]:
    return load_yaml(path)


def placeholder_offline_chemistry_payload(source_tool: str = "manual_prior") -> dict[str, Any]:
    confidence = default_physics_confidence(
        "placeholder",
        notes=[
            "Offline chemistry payload is a schema placeholder.",
            "No live CRANE/MOOSE coupling is used.",
        ],
    )
    return {
        "schema_version": 0.1,
        "source_tool": source_tool,
        "source_file": "",
        "species_outputs": [],
        "reaction_rate_outputs": [],
        "cross_section_metadata": [],
        "reduced_plasma_state_mapping": {
            "status": "not_mapped",
            "native_viennaps_targets": [
                "ionFlux",
                "etchantFlux",
                "passivationFlux",
                "meanEnergy_eV",
                "sigmaEnergy_eV",
                "ionExponent",
            ],
        },
        "physics_confidence": confidence,
        "guardrails": [
            "This payload is for offline/imported chemistry only.",
            "ViennaPS remains the feature-scale transport and geometry kernel.",
            "Imported chemistry values are priors until calibrated to process data.",
        ],
    }


def validate_offline_chemistry_payload(payload: dict[str, Any], *, strict: bool = False) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    required = {"source_tool", "source_file", "species_outputs", "reaction_rate_outputs", "reduced_plasma_state_mapping"}
    for field in sorted(required - set(payload)):
        issues.append({"severity": "error", "message": f"missing_field:{field}"})
    source_tool = str(payload.get("source_tool", ""))
    allowed = set(load_offline_chemistry_schema().get("offline_output_schema", {}).get("supported_source_tools", []))
    if source_tool and allowed and source_tool not in allowed:
        issues.append({"severity": "warning", "message": f"unregistered_source_tool:{source_tool}"})
    for list_field in ["species_outputs", "reaction_rate_outputs", "cross_section_metadata"]:
        if list_field in payload and not isinstance(payload[list_field], list):
            issues.append({"severity": "error", "message": f"{list_field}_must_be_list"})
    confidence = payload.get("physics_confidence")
    if isinstance(confidence, dict):
        for issue in validate_physics_confidence(confidence):
            issues.append({"severity": issue["severity"], "message": f"physics_confidence:{issue['message']}"})
    elif confidence is not None:
        issues.append({"severity": "error", "message": "physics_confidence_must_be_mapping"})
    if strict and any(issue["severity"] == "error" for issue in issues):
        raise ValueError(f"Invalid offline chemistry payload: {issues}")
    return issues


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate or create offline chemistry adapter payloads.")
    parser.add_argument("--payload", type=Path, default=None)
    parser.add_argument("--write-placeholder", type=Path, default=None)
    parser.add_argument("--source-tool", type=str, default="manual_prior")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-yaml", type=Path, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.payload:
        payload = json.loads(Path(args.payload).read_text()) if args.payload.suffix.lower() == ".json" else load_yaml(args.payload)
    else:
        payload = placeholder_offline_chemistry_payload(args.source_tool)
    if args.validate:
        print(json.dumps(validate_offline_chemistry_payload(payload), indent=2))
    else:
        print(json.dumps(payload, indent=2))
    if args.write_placeholder:
        write_yaml(payload, args.write_placeholder)
    if args.output_json:
        write_json(payload, args.output_json)
    if args.output_yaml:
        write_yaml(payload, args.output_yaml)


if __name__ == "__main__":
    main()
