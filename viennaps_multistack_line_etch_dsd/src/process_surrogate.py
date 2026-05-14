from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from io_utils import deep_merge_dicts, load_yaml


def _clamp(value: float, lower: float | None = None, upper: float | None = None) -> float:
    if lower is not None:
        value = max(lower, value)
    if upper is not None:
        value = min(upper, value)
    return value


def normalize_recipe(recipe: dict[str, float], coeffs: dict[str, Any]) -> dict[str, float]:
    normalization = coeffs["normalization"]
    normalized: dict[str, float] = {}
    for factor, factor_cfg in normalization.items():
        center = float(factor_cfg["center"])
        half_range = float(factor_cfg["half_range"])
        normalized[f"{factor}_norm"] = (float(recipe[factor]) - center) / half_range

    return {
        "RF_norm": normalized["RF_power_norm"],
        "pressure_norm": normalized["pressure_mTorr_norm"],
        "Ar_norm": normalized["Ar_norm"],
        "bias_norm": normalized["bias_norm"],
        "N2_norm": normalized["N2_norm"],
        "ratio_norm": normalized["CHF3_CF4_ratio_norm"],
    }


def derive_plasma_parameters(recipe: dict[str, float], coeffs: dict[str, Any]) -> dict[str, float]:
    norms = normalize_recipe(recipe, coeffs)
    iedf_cfg = coeffs["iedf"]
    iadf_cfg = coeffs["iadf"]
    flux_cfg = coeffs["flux"]
    chem_cfg = coeffs["chemistry"]
    sputter_cfg = coeffs["sputter"]
    charging_cfg = coeffs["charging"]
    profile_cfg = coeffs["profile"]

    mean_ion_energy_eV = (
        float(iedf_cfg["E0_eV"])
        + float(iedf_cfg["k_bias_eV_per_bias_unit"]) * float(recipe["bias"])
        + float(iedf_cfg["k_rf_norm_eV"]) * norms["RF_norm"]
    )
    mean_ion_energy_eV *= 1.0 - float(iedf_cfg["pressure_energy_loss_per_norm"]) * norms["pressure_norm"]
    mean_ion_energy_eV = _clamp(mean_ion_energy_eV, lower=5.0)

    iedf_sigma_eV = (
        float(iedf_cfg["sigma_base_eV"])
        + float(iedf_cfg["sigma_fraction_of_mean"]) * mean_ion_energy_eV
        + float(iedf_cfg["sigma_pressure_eV_per_norm"]) * max(0.0, norms["pressure_norm"])
    )
    ion_flux_scale = (
        float(flux_cfg["ion_flux_base"])
        + float(flux_cfg["rf_flux_gain_per_norm"]) * norms["RF_norm"]
        - float(flux_cfg["pressure_flux_loss_per_norm"]) * norms["pressure_norm"]
    )
    ion_flux_scale = _clamp(ion_flux_scale, lower=0.1)

    angular_spread_deg = (
        float(iadf_cfg["base_sigma_deg"])
        + float(iadf_cfg["pressure_sigma_deg_per_norm"]) * norms["pressure_norm"]
    )
    angular_spread_deg = _clamp(
        angular_spread_deg,
        lower=float(iadf_cfg["min_sigma_deg"]),
        upper=float(iadf_cfg["max_sigma_deg"]),
    )

    polymer_passivation_scale = (
        1.0
        + float(chem_cfg["chf3_passivation_gain_per_ratio_norm"]) * norms["ratio_norm"]
        + float(chem_cfg["n2_passivation_gain_per_norm"]) * norms["N2_norm"]
    )
    polymer_passivation_scale = _clamp(polymer_passivation_scale, lower=0.1)

    chemical_oxide_scale = (
        1.0
        + float(chem_cfg["cf4_rich_oxide_gain_per_negative_ratio_norm"]) * max(0.0, -norms["ratio_norm"])
        - float(chem_cfg["n2_etch_inhibition_per_norm"]) * max(0.0, norms["N2_norm"])
    )
    chemical_oxide_scale = _clamp(chemical_oxide_scale, lower=0.15)

    isotropic_etch_scale = (
        1.0
        + float(chem_cfg["isotropic_gain_cf4_rich"]) * max(0.0, -norms["ratio_norm"])
        + 0.10 * norms["pressure_norm"]
        - 0.10 * max(0.0, norms["ratio_norm"])
    )
    isotropic_etch_scale = _clamp(isotropic_etch_scale, lower=0.1)

    sputter_scale = (
        1.0
        + float(sputter_cfg["ar_sputter_gain_per_norm"]) * norms["Ar_norm"]
        + float(sputter_cfg["bias_sputter_gain_per_norm"]) * norms["bias_norm"]
    )
    sputter_scale = _clamp(sputter_scale, lower=0.1)

    energy_above_threshold = max(0.0, mean_ion_energy_eV - float(sputter_cfg["energy_threshold_eV"]))
    energy_yield = energy_above_threshold ** float(sputter_cfg["energy_yield_exponent"])
    energy_yield_scale = 1.0 + 0.03 * energy_yield

    directional_etch_scale = ion_flux_scale * chemical_oxide_scale * (1.0 + 0.10 * norms["bias_norm"]) * energy_yield_scale
    directional_etch_scale = _clamp(directional_etch_scale, lower=0.1)

    sidewall_protection_scale = polymer_passivation_scale * (
        1.0 + float(profile_cfg["sidewall_passivation_strength"]) * max(0.0, norms["ratio_norm"])
    )
    sidewall_protection_scale = _clamp(sidewall_protection_scale, lower=0.2)

    mask_sputter_scale = sputter_scale * (1.0 + 0.15 * max(0.0, norms["Ar_norm"] + norms["bias_norm"]))
    mask_sputter_scale = _clamp(mask_sputter_scale, lower=0.1)

    charging_neutralization = (
        1.0
        + float(charging_cfg["neutralization_pressure_gain"]) * max(0.0, norms["pressure_norm"])
        + float(charging_cfg["n2_neutralization_gain"]) * max(0.0, norms["N2_norm"])
    )
    charging_risk_base = ion_flux_scale * mean_ion_energy_eV / 150.0
    charging_risk_base *= float(charging_cfg["dielectric_factor"]) * float(charging_cfg["risk_scale"])
    if charging_cfg.get("enabled", True):
        charging_risk_base /= max(0.2, charging_neutralization)
    else:
        charging_risk_base = 0.0

    gouge_risk_base = (
        max(0.0, norms["Ar_norm"])
        * max(0.0, norms["bias_norm"])
        * max(0.0, -norms["ratio_norm"] + 0.2)
        * max(0.0, -norms["pressure_norm"] + 0.2)
    )
    microtrench_risk_base = max(0.0, norms["bias_norm"]) * max(0.0, norms["Ar_norm"]) * max(0.0, -norms["pressure_norm"])
    microtrench_risk_base *= 1.0 + float(profile_cfg["microtrench_ar_gain"]) * max(0.0, norms["Ar_norm"])
    microtrench_risk_base *= 1.0 + float(profile_cfg["microtrench_bias_gain"]) * max(0.0, norms["bias_norm"])

    plasma = {
        **norms,
        "ion_flux_scale": float(ion_flux_scale),
        "mean_ion_energy_eV": float(mean_ion_energy_eV),
        "iedf_sigma_eV": float(iedf_sigma_eV),
        "angular_spread_deg": float(angular_spread_deg),
        "directional_etch_scale": float(directional_etch_scale),
        "isotropic_etch_scale": float(isotropic_etch_scale),
        "polymer_passivation_scale": float(polymer_passivation_scale),
        "sidewall_protection_scale": float(sidewall_protection_scale),
        "sputter_scale": float(sputter_scale),
        "mask_sputter_scale": float(mask_sputter_scale),
        "chemical_oxide_scale": float(chemical_oxide_scale),
        "charging_risk_base": float(charging_risk_base),
        "gouge_risk_base": float(gouge_risk_base),
        "microtrench_risk_base": float(microtrench_risk_base),
        "energy_yield": float(energy_yield),
        "iedf_bimodal": bool(iedf_cfg.get("use_bimodal", False)),
    }
    return plasma


def generate_iedf(plasma: dict[str, float], n_points: int = 401) -> pd.DataFrame:
    mean_E = float(plasma["mean_ion_energy_eV"])
    sigma = max(1e-6, float(plasma["iedf_sigma_eV"]))
    energy_max = max(mean_E + 4.0 * sigma, 100.0)
    energy = np.linspace(0.0, energy_max, n_points)

    if plasma.get("iedf_bimodal", False):
        e_low = 0.65 * mean_E
        e_high = 1.25 * mean_E
        sigma_low = max(1e-6, 0.7 * sigma)
        sigma_high = max(1e-6, 1.1 * sigma)
        density = (
            0.55 * np.exp(-0.5 * ((energy - e_low) / sigma_low) ** 2) / (sigma_low * np.sqrt(2.0 * np.pi))
            + 0.45 * np.exp(-0.5 * ((energy - e_high) / sigma_high) ** 2) / (sigma_high * np.sqrt(2.0 * np.pi))
        )
    else:
        density = np.exp(-0.5 * ((energy - mean_E) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))

    density = density / np.trapezoid(density, energy)
    return pd.DataFrame({"energy_eV": energy, "probability_density": density})


def generate_iadf(plasma: dict[str, float], n_points: int = 181) -> pd.DataFrame:
    sigma = max(1e-6, float(plasma["angular_spread_deg"]))
    angles = np.linspace(-45.0, 45.0, n_points)
    density = np.exp(-0.5 * (angles / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
    density = density / np.trapezoid(density, angles)
    return pd.DataFrame({"angle_deg": angles, "probability_density": density})


def material_rate_table(recipe: dict[str, float], plasma: dict[str, float], base_rates: dict[str, Any]) -> dict[str, dict[str, float]]:
    _ = recipe
    base = base_rates["base_rates_nm_per_min"]
    rates: dict[str, dict[str, float]] = {}

    for material in ("OXIDE", "SIARC", "SOC", "SILICON"):
        directional = float(base[material]["directional"])
        isotropic = float(base[material]["isotropic"])
        sputter = float(base[material]["sputter"])

        if material == "OXIDE":
            dir_rate = directional * plasma["directional_etch_scale"]
            iso_rate = isotropic * plasma["isotropic_etch_scale"] / plasma["polymer_passivation_scale"]
            sputter_rate = sputter * plasma["sputter_scale"] * (1.0 + 0.02 * plasma["energy_yield"])
        elif material in {"SIARC", "SOC"}:
            dir_rate = directional * (0.5 * plasma["directional_etch_scale"] + 0.5 * plasma["sputter_scale"]) / plasma["polymer_passivation_scale"]
            iso_rate = isotropic * (0.7 * plasma["isotropic_etch_scale"] + 0.3 * plasma["sputter_scale"]) / max(0.6, plasma["sidewall_protection_scale"])
            sputter_rate = sputter * plasma["mask_sputter_scale"]
        else:
            dir_rate = directional * plasma["sputter_scale"] * max(0.2, plasma["directional_etch_scale"]) * (1.0 + 0.5 * plasma["gouge_risk_base"])
            iso_rate = isotropic * max(0.15, plasma["isotropic_etch_scale"] / plasma["polymer_passivation_scale"])
            sputter_rate = sputter * plasma["sputter_scale"] * (1.0 + 0.6 * plasma["gouge_risk_base"])

        total_bottom_rate = dir_rate + 0.35 * sputter_rate
        total_sidewall_rate = iso_rate / max(0.8, plasma["sidewall_protection_scale"]) + 0.05 * sputter_rate
        rates[material] = {
            "directional_nm_per_min": float(max(0.0, dir_rate)),
            "isotropic_nm_per_min": float(max(0.0, iso_rate)),
            "sputter_nm_per_min": float(max(0.0, sputter_rate)),
            "total_bottom_rate_nm_per_min": float(max(0.0, total_bottom_rate)),
            "total_sidewall_rate_nm_per_min": float(max(0.0, total_sidewall_rate)),
        }

    return rates


def compute_process_score(metrics: dict[str, float], coeffs: dict[str, Any]) -> float:
    scoring = coeffs["scoring"]
    oxide_clear = float(metrics.get("oxide_clear_pct", 0.0)) / 100.0
    sidewall_angle = float(metrics.get("sidewall_angle_deg", 0.0))
    mask_loss = float(metrics.get("SiARC_loss_nm", 0.0)) + float(metrics.get("SOC_loss_nm", 0.0))
    silicon_gouge = float(metrics.get("silicon_recess_max_nm", 0.0))
    bow_nm = float(metrics.get("bow_nm", 0.0))
    microtrench = float(metrics.get("microtrench_score", 0.0))
    charging = float(metrics.get("charging_risk_score", 0.0))

    verticality = max(0.0, 1.0 - abs(90.0 - sidewall_angle) / 15.0)
    mask_survival = max(0.0, 1.0 - mask_loss / 250.0)

    score = 0.0
    score += float(scoring["oxide_clear_weight"]) * oxide_clear
    score += float(scoring["verticality_weight"]) * verticality
    score += float(scoring["mask_survival_weight"]) * mask_survival
    score -= float(scoring["silicon_gouge_penalty"]) * (silicon_gouge / 20.0)
    score -= float(scoring["bow_penalty"]) * (bow_nm / 25.0)
    score -= float(scoring["microtrench_penalty"]) * (microtrench / 20.0)
    score -= float(scoring["charging_penalty"]) * charging
    return float(score)


def update_coefficients_from_calibration(
    fitted_coefficients_yaml: str | Path | dict[str, Any],
    base_coeffs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(fitted_coefficients_yaml, (str, Path)):
        calibration_payload = load_yaml(fitted_coefficients_yaml)
    else:
        calibration_payload = fitted_coefficients_yaml

    if "merged_coefficients" in calibration_payload:
        merged = calibration_payload["merged_coefficients"]
        if not isinstance(merged, dict):
            raise ValueError("`merged_coefficients` must be a mapping.")
        return merged

    expected_sections = {"normalization", "iedf", "iadf", "flux", "chemistry", "sputter", "charging", "profile", "scoring"}
    if expected_sections.issubset(calibration_payload.keys()):
        return calibration_payload

    if base_coeffs is None:
        if isinstance(calibration_payload.get("base_coefficients_snapshot"), dict):
            base_coeffs = calibration_payload["base_coefficients_snapshot"]
        else:
            raise ValueError(
                "Calibration payload did not include `merged_coefficients` or `base_coefficients_snapshot`, "
                "and no `base_coeffs` argument was provided."
            )

    overrides = calibration_payload.get("surrogate_overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("`surrogate_overrides` must be a mapping when provided.")
    return deep_merge_dicts(base_coeffs, overrides)
