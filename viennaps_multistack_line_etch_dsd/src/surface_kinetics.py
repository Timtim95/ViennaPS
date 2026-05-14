from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .io_utils import PROJECT_ROOT, write_json, write_yaml
    from .material_database import load_material_database, material_record
    from .plasma_state import load_plasma_state, plasma_state_from_native_process, load_process_cfg_from_native_config
except ImportError:  # pragma: no cover
    from io_utils import PROJECT_ROOT, write_json, write_yaml
    from material_database import load_material_database, material_record
    from plasma_state import load_plasma_state, plasma_state_from_native_process, load_process_cfg_from_native_config


DEFAULT_MATERIAL_DB = PROJECT_ROOT / "config" / "material_database.yaml"


def default_surface_coefficients(material_name: str, material_db: dict[str, Any]) -> dict[str, float]:
    record = material_record(material_db, material_name)
    sticking_text = str(record.chemistry_priors.get("polymer_sticking_tendency", "unknown")).lower()
    reactivity_text = str(record.chemistry_priors.get("fluorine_reactivity", "unknown")).lower()

    sticking_lookup = {
        "low": 0.15,
        "medium": 0.35,
        "high": 0.65,
        "explicit_layer": 0.85,
        "unknown": 0.30,
    }
    reactivity_lookup = {
        "low": 0.20,
        "medium": 0.45,
        "high": 0.70,
        "high_with_ion_assistance": 0.80,
        "formulation_dependent": 0.40,
        "material_specific": 0.35,
        "chemistry_dependent": 0.35,
        "unknown": 0.30,
    }
    polymer_sticking = _lookup_text_prior(sticking_text, sticking_lookup, default=0.30)
    neutral_reactivity = _lookup_text_prior(reactivity_text, reactivity_lookup, default=0.30)

    return {
        "neutral_reaction_probability_prior": neutral_reactivity,
        "polymer_sticking_probability_prior": polymer_sticking,
        "ion_polymer_removal_probability_prior": 0.35,
        "ion_activation_probability_prior": 0.50,
        "physical_sputter_weight_prior": 0.20,
    }


def estimate_surface_flux_balance(
    plasma_state: dict[str, Any],
    material_name: str,
    material_db: dict[str, Any],
    coefficients: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Reduced competitive etch/passivation balance for calibration priors.

    This is intentionally not wired directly as geometry forcing. It produces
    interpretable priors that can be used to set or audit native ViennaPS
    `etchantFlux`, `polyFlux`, and material parameters.
    """

    coeffs = default_surface_coefficients(material_name, material_db)
    if coefficients:
        coeffs.update({key: float(value) for key, value in coefficients.items()})

    neutral_flux = _sum_fluxes(plasma_state.get("neutral_species_fluxes", {}))
    polymer_flux = _sum_fluxes(plasma_state.get("polymer_precursor_fluxes", {}))
    ion_flux = _sum_fluxes(plasma_state.get("ion_populations", {}))
    native = plasma_state.get("native_viennaps_inputs", {})
    mean_energy = float(native.get("meanEnergy_eV") or 0.0)

    chemical_drive = neutral_flux * coeffs["neutral_reaction_probability_prior"]
    polymer_growth = polymer_flux * coeffs["polymer_sticking_probability_prior"]
    ion_activation = ion_flux * coeffs["ion_activation_probability_prior"] * _energy_activation(mean_energy)
    ion_polymer_removal = ion_flux * coeffs["ion_polymer_removal_probability_prior"] * _energy_activation(mean_energy)
    sputter_drive = ion_flux * coeffs["physical_sputter_weight_prior"] * _energy_activation(mean_energy)

    polymer_net = polymer_growth - ion_polymer_removal
    passivation_inhibition = max(0.0, polymer_net)
    etch_drive = max(0.0, chemical_drive + ion_activation + sputter_drive - passivation_inhibition)
    passivation_index = polymer_growth / max(ion_polymer_removal + chemical_drive, 1.0e-12)
    ion_assistance_index = ion_activation / max(chemical_drive, 1.0e-12)

    return {
        "material": material_name,
        "model": "reduced_competitive_surface_balance_prior",
        "not_geometry_forcing": True,
        "inputs": {
            "neutral_flux_proxy": neutral_flux,
            "polymer_flux_proxy": polymer_flux,
            "ion_flux_proxy": ion_flux,
            "mean_energy_eV": mean_energy,
        },
        "coefficients": coeffs,
        "components": {
            "chemical_neutral_component": chemical_drive,
            "ion_enhanced_component": ion_activation,
            "physical_sputter_component": sputter_drive,
            "polymer_growth_component": polymer_growth,
            "ion_polymer_removal_component": ion_polymer_removal,
            "passivation_inhibition": passivation_inhibition,
        },
        "indices": {
            "etch_drive_proxy": etch_drive,
            "passivation_index": passivation_index,
            "ion_assistance_index": ion_assistance_index,
            "polymer_net_growth_proxy": polymer_net,
        },
    }


def suggest_native_flux_adjustment(balance: dict[str, Any], base_native_inputs: dict[str, Any]) -> dict[str, float]:
    """Translate reduced balance into conservative native flux multipliers.

    These are audit suggestions only. They should be reviewed before use in a
    native run config.
    """

    indices = balance["indices"]
    passivation_index = float(indices["passivation_index"])
    ion_assistance_index = float(indices["ion_assistance_index"])
    native = {
        "ionFlux": float(base_native_inputs.get("ionFlux", 0.0)),
        "etchantFlux": float(base_native_inputs.get("etchantFlux", 0.0)),
        "passivationFlux": float(base_native_inputs.get("polyFlux", base_native_inputs.get("passivationFlux", 0.0))),
    }
    return {
        "ionFlux": native["ionFlux"] * float(np.clip(0.85 + 0.15 * ion_assistance_index, 0.6, 1.4)),
        "etchantFlux": native["etchantFlux"] * float(np.clip(1.0 / max(0.8, passivation_index), 0.7, 1.3)),
        "passivationFlux": native["passivationFlux"] * float(np.clip(passivation_index, 0.7, 1.5)),
    }


def _sum_fluxes(group: dict[str, Any]) -> float:
    total = 0.0
    for values in group.values():
        if isinstance(values, dict) and values.get("flux_proxy") is not None:
            total += float(values["flux_proxy"])
    return float(total)


def _energy_activation(mean_energy_eV: float, threshold_eV: float = 25.0, scale_eV: float = 75.0) -> float:
    return float(np.clip((mean_energy_eV - threshold_eV) / max(scale_eV, 1.0e-12), 0.0, 2.0))


def _lookup_text_prior(text: str, lookup: dict[str, float], *, default: float) -> float:
    for key, value in lookup.items():
        if key in text:
            return float(value)
    return float(default)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate reduced surface-kinetics priors from plasma-state files.")
    parser.add_argument("--material-database", type=Path, default=DEFAULT_MATERIAL_DB)
    parser.add_argument("--material", type=str, default="SiO2")
    parser.add_argument("--plasma-state", type=Path, default=None)
    parser.add_argument("--from-native-config", type=Path, default=None)
    parser.add_argument("--suggest-native-adjustment", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-yaml", type=Path, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    material_db = load_material_database(args.material_database)
    if args.plasma_state:
        state = load_plasma_state(args.plasma_state)
    elif args.from_native_config:
        state = plasma_state_from_native_process(load_process_cfg_from_native_config(args.from_native_config))
    else:
        state = plasma_state_from_native_process(
            {
                "ionFlux": 18.0,
                "etchantFlux": 48.0,
                "passivationFlux": 2.8,
                "meanEnergy_eV": 55.0,
                "sigmaEnergy_eV": 8.0,
                "ionExponent": 100.0,
            }
        )

    balance = estimate_surface_flux_balance(state, args.material, material_db)
    payload: dict[str, Any] = {"surface_balance": balance}
    if args.suggest_native_adjustment:
        payload["native_flux_adjustment_suggestion"] = suggest_native_flux_adjustment(
            balance,
            state.get("native_viennaps_inputs", {}),
        )
    print(json.dumps(payload, indent=2))
    if args.output_json:
        write_json(payload, args.output_json)
    if args.output_yaml:
        write_yaml(payload, args.output_yaml)


if __name__ == "__main__":
    main()
