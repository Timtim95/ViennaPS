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


DEFAULT_SCHEMA = PROJECT_ROOT / "config" / "plasma_state_schema.yaml"
DEFAULT_NATIVE_CONFIG = PROJECT_ROOT / "config" / "native_pcm_transport.yaml"


def load_plasma_state(path: Path | str) -> dict[str, Any]:
    state = load_yaml(path)
    validate_plasma_state(state, strict=True)
    return state


def validate_plasma_state(state: dict[str, Any], *, strict: bool = False) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    required = [
        "metadata",
        "native_viennaps_inputs",
        "ion_populations",
        "neutral_species_fluxes",
        "polymer_precursor_fluxes",
    ]
    for section in required:
        if section not in state:
            issues.append({"severity": "error", "message": f"missing_section:{section}"})

    native = state.get("native_viennaps_inputs", {})
    for key in ["ionFlux", "etchantFlux", "polyFlux", "meanEnergy_eV", "sigmaEnergy_eV", "ionExponent"]:
        if key not in native:
            issues.append({"severity": "warning", "message": f"missing_native_input:{key}"})
        elif native.get(key) is None:
            issues.append({"severity": "info", "message": f"unset_native_input:{key}"})

    for species_group in ["ion_populations", "neutral_species_fluxes", "polymer_precursor_fluxes"]:
        group = state.get(species_group, {})
        if not isinstance(group, dict):
            issues.append({"severity": "error", "message": f"{species_group}_not_mapping"})
            continue
        for species, values in group.items():
            if not isinstance(values, dict):
                issues.append({"severity": "error", "message": f"{species_group}.{species}_not_mapping"})
            elif values.get("flux_proxy") is None:
                issues.append({"severity": "info", "message": f"unset_flux_proxy:{species_group}.{species}"})

    confidence_records = state.get("physics_confidence", {})
    if confidence_records and not isinstance(confidence_records, dict):
        issues.append({"severity": "error", "message": "physics_confidence_not_mapping"})
    elif isinstance(confidence_records, dict):
        for scope, record in confidence_records.items():
            if not isinstance(record, dict):
                issues.append({"severity": "error", "message": f"physics_confidence.{scope}_not_mapping"})
                continue
            for confidence_issue in validate_physics_confidence(record):
                issues.append(
                    {
                        "severity": confidence_issue["severity"],
                        "message": f"physics_confidence.{scope}:{confidence_issue['message']}",
                    }
                )

    if strict and any(issue["severity"] == "error" for issue in issues):
        raise ValueError(f"Invalid plasma state: {issues}")
    return issues


def plasma_state_from_native_process(
    process_cfg: dict[str, Any],
    *,
    source: str = "native_process_prior",
    recipe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a reduced plasma-state proxy from native ViennaPS inputs.

    This is not a chemistry solver. It creates an explicit species-state object
    so later CRANE/LXCat/OES outputs can replace recipe-derived proxies without
    changing downstream code.
    """

    ion_flux = float(process_cfg.get("ionFlux", 0.0))
    etchant_flux = float(process_cfg.get("etchantFlux", 0.0))
    poly_flux = float(process_cfg.get("passivationFlux", process_cfg.get("polyFlux", 0.0)))
    mean_energy = float(process_cfg.get("meanEnergy_eV", 0.0))
    sigma_energy = float(process_cfg.get("sigmaEnergy_eV", 0.0))
    ion_exponent = float(process_cfg.get("ionExponent", 0.0))

    # Deliberately simple proxy partitioning. Real species fractions should
    # come from OES, a reduced chemistry model, or calibrated plasma data.
    ar_plus_fraction = float(process_cfg.get("Ar_plus_fraction_prior", 0.65))
    cfx_plus_fraction = max(0.0, 1.0 - ar_plus_fraction)

    state = {
        "metadata": {
            "schema_version": 0.1,
            "source_type": source,
            "source_quality": "uncalibrated_prior",
            "notes": [
                "Created from native ViennaPS effective process inputs.",
                "Species fractions are placeholders until chemistry/OES calibration is added.",
            ],
        },
        "physics_confidence": {
            "native_process_mapping": default_physics_confidence(
                "prior",
                notes=[
                    "Effective ViennaPS process inputs are calibration priors, not reactor-scale predictions.",
                ],
            ),
            "species_partitioning": default_physics_confidence(
                "placeholder",
                notes=[
                    "Ar+/CFx+ and F/CFx species partitions are placeholders until LXCat/OES/CRANE data are imported.",
                ],
            ),
            "electron_kinetics": default_physics_confidence(
                "placeholder",
                notes=[
                    "EEDF and electron-impact rate coefficients are not solved in this native topography layer.",
                ],
            ),
            "sheath_charging": default_physics_confidence(
                "placeholder",
                notes=[
                    "Charging and sheath steering are reserved for future reduced correction layers.",
                ],
            ),
        },
        "recipe": recipe or {},
        "native_viennaps_inputs": {
            "ionFlux": ion_flux,
            "etchantFlux": etchant_flux,
            "polyFlux": poly_flux,
            "meanEnergy_eV": mean_energy,
            "sigmaEnergy_eV": sigma_energy,
            "ionExponent": ion_exponent,
        },
        "ion_populations": {
            "Ar+": {
                "flux_proxy": ion_flux * ar_plus_fraction,
                "fraction_prior": ar_plus_fraction,
                "mean_energy_eV": mean_energy,
                "sigma_energy_eV": sigma_energy,
                "angular_model": "power_cosine",
                "angular_exponent": ion_exponent,
            },
            "CFx+": {
                "flux_proxy": ion_flux * cfx_plus_fraction,
                "fraction_prior": cfx_plus_fraction,
                "mean_energy_eV": mean_energy,
                "sigma_energy_eV": sigma_energy,
                "angular_model": "power_cosine",
                "angular_exponent": ion_exponent,
            },
        },
        "neutral_species_fluxes": {
            "F": {"flux_proxy": 0.70 * etchant_flux, "source": "etchantFlux_partition_prior"},
            "CF": {"flux_proxy": 0.15 * etchant_flux, "source": "etchantFlux_partition_prior"},
            "CF3": {"flux_proxy": 0.15 * etchant_flux, "source": "etchantFlux_partition_prior"},
        },
        "polymer_precursor_fluxes": {
            "CF2": {"flux_proxy": 0.75 * poly_flux, "sticking_prior": None, "source": "polyFlux_partition_prior"},
            "CxFy": {"flux_proxy": 0.25 * poly_flux, "sticking_prior": None, "source": "polyFlux_partition_prior"},
        },
        "electron_kinetics": {
            "eedf_model": "not_solved",
            "mean_electron_energy_eV": None,
            "lxcat_cross_section_sources": [],
            "lxcat_cross_section_metadata": [],
            "reduced_rate_coefficients": [],
        },
        "diagnostic_priors": {
            "oes_features": [],
            "oes_inference_status": "not_connected",
        },
        "offline_chemistry_sources": {
            "lxcat": [],
            "crane": [],
            "replachem": [],
            "plaschem_reference": [],
        },
        "surface_state_coupling": {
            "enabled": False,
            "status": "observational_export_only",
            "notes": [
                "Surface-state variables are exported after native transport calculations.",
                "They do not alter ViennaPS geometry in this version.",
            ],
        },
    }
    return state


def load_process_cfg_from_native_config(path: Path | str) -> dict[str, Any]:
    config = load_yaml(path)
    process = dict(config.get("process", {}))
    if not process:
        raise ValueError(f"No `process` section found in {path}")
    return process


def native_inputs_from_plasma_state(state: dict[str, Any]) -> dict[str, float]:
    native = state.get("native_viennaps_inputs", {})
    mapping = {
        "ionFlux": "ionFlux",
        "etchantFlux": "etchantFlux",
        "polyFlux": "passivationFlux",
        "meanEnergy_eV": "meanEnergy_eV",
        "sigmaEnergy_eV": "sigmaEnergy_eV",
        "ionExponent": "ionExponent",
    }
    output: dict[str, float] = {}
    for source_key, target_key in mapping.items():
        value = native.get(source_key)
        if value is not None:
            output[target_key] = float(value)
    return output


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create and validate reduced plasma-state files.")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--from-native-config", type=Path, default=None)
    parser.add_argument("--state", type=Path, default=None)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--print-native-inputs", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.from_native_config:
        process_cfg = load_process_cfg_from_native_config(args.from_native_config)
        state = plasma_state_from_native_process(process_cfg, source=f"native_config:{args.from_native_config}")
    elif args.state:
        state = load_plasma_state(args.state)
    else:
        state = load_yaml(args.schema)

    if args.validate:
        issues = validate_plasma_state(state)
        print(json.dumps(issues, indent=2))
    elif args.print_native_inputs:
        print(json.dumps(native_inputs_from_plasma_state(state), indent=2))
    else:
        print(json.dumps(state, indent=2))

    if args.output:
        write_yaml(state, args.output)
    if args.output_json:
        write_json(state, args.output_json)


if __name__ == "__main__":
    main()
