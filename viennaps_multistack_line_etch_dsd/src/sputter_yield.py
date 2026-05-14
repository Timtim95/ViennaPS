from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.optimize import curve_fit

try:
    from .io_utils import PROJECT_ROOT, ensure_directory, save_dataframe, write_json, write_yaml
except ImportError:  # pragma: no cover
    from io_utils import PROJECT_ROOT, ensure_directory, save_dataframe, write_json, write_yaml


DEFAULT_SRIM_TEMPLATE = PROJECT_ROOT / "data" / "srim" / "srim_yield_template.csv"
REQUIRED_COLUMNS = {
    "material",
    "projectile",
    "energy_eV",
    "incidence_angle_deg",
    "sputter_yield_atoms_per_ion",
}


@dataclass
class SputterYieldLookup:
    material: str
    projectile: str
    dataframe: pd.DataFrame
    _linear: Any
    _nearest: Any

    def yield_at(self, energy_eV: float, incidence_angle_deg: float, *, clamp: bool = True) -> float:
        if self.dataframe.empty:
            raise ValueError(f"No sputter-yield rows for {self.projectile} on {self.material}.")

        energy = float(energy_eV)
        angle = float(incidence_angle_deg)
        if clamp:
            energy = float(np.clip(energy, self.dataframe["energy_eV"].min(), self.dataframe["energy_eV"].max()))
            angle = float(
                np.clip(
                    angle,
                    self.dataframe["incidence_angle_deg"].min(),
                    self.dataframe["incidence_angle_deg"].max(),
                )
            )

        point = np.array([[energy, angle]], dtype=float)
        value = self._linear(point)
        if np.isnan(value).any():
            value = self._nearest(point)
        return float(np.asarray(value).ravel()[0])

    def evaluate_grid(self, energies_eV: list[float], angles_deg: list[float]) -> pd.DataFrame:
        rows: list[dict[str, float | str]] = []
        for energy in energies_eV:
            for angle in angles_deg:
                rows.append(
                    {
                        "material": self.material,
                        "projectile": self.projectile,
                        "energy_eV": float(energy),
                        "incidence_angle_deg": float(angle),
                        "sputter_yield_atoms_per_ion": self.yield_at(float(energy), float(angle)),
                    }
                )
        return pd.DataFrame(rows)


def load_srim_yield_table(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"SRIM yield table missing required columns: {missing}")
    if df.empty:
        return df
    for column in ["energy_eV", "incidence_angle_deg", "sputter_yield_atoms_per_ion"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.dropna(subset=["material", "projectile", "energy_eV", "incidence_angle_deg", "sputter_yield_atoms_per_ion"])
    df = df[df["sputter_yield_atoms_per_ion"] >= 0.0]
    return df.reset_index(drop=True)


def validate_srim_yield_table(df: pd.DataFrame) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if df.empty:
        return [{"severity": "warning", "message": "SRIM yield table has no populated rows."}]
    for (material, projectile), group in df.groupby(["material", "projectile"]):
        if group["energy_eV"].nunique() < 2:
            issues.append(_issue(material, projectile, "fewer_than_two_energy_points", "warning"))
        if group["incidence_angle_deg"].nunique() < 2:
            issues.append(_issue(material, projectile, "fewer_than_two_angle_points", "warning"))
        if group["sputter_yield_atoms_per_ion"].max() == 0.0:
            issues.append(_issue(material, projectile, "all_yields_zero", "warning"))
    return issues


def build_lookup(df: pd.DataFrame, material: str, projectile: str) -> SputterYieldLookup:
    subset = df[
        (df["material"].astype(str).str.lower() == material.lower())
        & (df["projectile"].astype(str).str.lower() == projectile.lower())
    ].copy()
    if subset.empty:
        raise ValueError(f"No rows found for projectile `{projectile}` on material `{material}`.")

    points = subset[["energy_eV", "incidence_angle_deg"]].to_numpy(dtype=float)
    values = subset["sputter_yield_atoms_per_ion"].to_numpy(dtype=float)
    if len(subset) >= 3 and subset["energy_eV"].nunique() >= 2 and subset["incidence_angle_deg"].nunique() >= 2:
        linear = LinearNDInterpolator(points, values, fill_value=np.nan)
    else:
        linear = NearestNDInterpolator(points, values)
    nearest = NearestNDInterpolator(points, values)
    return SputterYieldLookup(material=material, projectile=projectile, dataframe=subset, _linear=linear, _nearest=nearest)


def summarize_srim_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "material",
                "projectile",
                "rows",
                "energy_min_eV",
                "energy_max_eV",
                "angle_min_deg",
                "angle_max_deg",
                "yield_min_atoms_per_ion",
                "yield_max_atoms_per_ion",
            ]
        )
    rows: list[dict[str, Any]] = []
    for (material, projectile), group in df.groupby(["material", "projectile"]):
        rows.append(
            {
                "material": material,
                "projectile": projectile,
                "rows": int(len(group)),
                "energy_min_eV": float(group["energy_eV"].min()),
                "energy_max_eV": float(group["energy_eV"].max()),
                "angle_min_deg": float(group["incidence_angle_deg"].min()),
                "angle_max_deg": float(group["incidence_angle_deg"].max()),
                "yield_min_atoms_per_ion": float(group["sputter_yield_atoms_per_ion"].min()),
                "yield_max_atoms_per_ion": float(group["sputter_yield_atoms_per_ion"].max()),
            }
        )
    return pd.DataFrame(rows)


def fit_threshold_power_law(
    df: pd.DataFrame,
    material: str,
    projectile: str,
    *,
    angle_deg: float = 0.0,
) -> dict[str, float | str]:
    """Fit Y(E) = amplitude * max(E - threshold, 0) ** exponent at one angle.

    This is a compact proxy for native model calibration, not a replacement for
    the full angle-energy lookup.
    """

    lookup = build_lookup(df, material, projectile)
    energies = np.sort(lookup.dataframe["energy_eV"].unique())
    if len(energies) < 4:
        raise ValueError("At least four energy points are recommended for threshold-power-law fitting.")
    yields = np.array([lookup.yield_at(float(energy), angle_deg) for energy in energies], dtype=float)

    def model(energy: np.ndarray, amplitude: float, threshold: float, exponent: float) -> np.ndarray:
        return amplitude * np.maximum(energy - threshold, 0.0) ** exponent

    threshold0 = float(max(0.0, energies[np.argmax(yields > 0.0)] if np.any(yields > 0.0) else energies.min()))
    params, _ = curve_fit(
        model,
        energies,
        yields,
        p0=[max(float(yields.max()), 1.0e-6) / max(float(energies.max() - threshold0), 1.0), threshold0, 0.5],
        bounds=([0.0, 0.0, 0.05], [np.inf, float(energies.max()), 3.0]),
        maxfev=10000,
    )
    fitted = model(energies, *params)
    mae = float(np.mean(np.abs(fitted - yields)))
    return {
        "material": material,
        "projectile": projectile,
        "fit_type": "threshold_power_law",
        "angle_deg": float(angle_deg),
        "amplitude": float(params[0]),
        "threshold_energy_eV": float(params[1]),
        "exponent": float(params[2]),
        "mae_atoms_per_ion": mae,
        "rows_used": int(len(energies)),
    }


def fit_to_viennaps_sputter_prior(
    fit: dict[str, float | str],
    *,
    reference_energy_eV: float = 100.0,
    beta_reference: float = 0.10,
) -> dict[str, Any]:
    """Convert a SRIM fit into conservative native ViennaPS sputter priors.

    ViennaPS fluorocarbon material parameters are model-specific, so this does
    not claim a direct unit conversion. It provides a documented starting point:
    threshold maps to `Eth_sp`, while the fitted yield at a reference energy
    scales a relative `beta_p` around `beta_reference`.
    """

    amplitude = float(fit["amplitude"])
    threshold = float(fit["threshold_energy_eV"])
    exponent = float(fit["exponent"])
    reference_yield = amplitude * max(float(reference_energy_eV) - threshold, 0.0) ** exponent
    beta_p = float(beta_reference) * max(reference_yield, 0.0)
    return {
        "material": fit["material"],
        "projectile": fit["projectile"],
        "source_fit_type": fit["fit_type"],
        "reference_energy_eV": float(reference_energy_eV),
        "reference_yield_atoms_per_ion": float(reference_yield),
        "viennaps_prior": {
            "Eth_sp": threshold,
            "beta_p": beta_p,
        },
        "conversion_status": "calibration_prior_not_unit_exact",
        "notes": [
            "SRIM/TRIM sputter yields are ballistic sputter priors.",
            "beta_p scaling must be calibrated against measured etch or ion-beam data.",
        ],
    }


def effective_yield_from_distributions(
    lookup: SputterYieldLookup,
    energy_distribution: pd.DataFrame,
    angle_distribution: pd.DataFrame,
) -> float:
    required_energy = {"energy_eV", "probability_density"}
    required_angle = {"angle_deg", "probability_density"}
    if not required_energy.issubset(energy_distribution.columns):
        raise ValueError(f"Energy distribution must include {sorted(required_energy)}")
    if not required_angle.issubset(angle_distribution.columns):
        raise ValueError(f"Angle distribution must include {sorted(required_angle)}")

    energies = energy_distribution["energy_eV"].to_numpy(dtype=float)
    e_pdf = energy_distribution["probability_density"].to_numpy(dtype=float)
    angles = np.abs(angle_distribution["angle_deg"].to_numpy(dtype=float))
    a_pdf = angle_distribution["probability_density"].to_numpy(dtype=float)
    e_norm = np.trapz(e_pdf, energies)
    a_norm = np.trapz(a_pdf, angles)
    if e_norm <= 0.0 or a_norm <= 0.0:
        raise ValueError("Energy and angle distributions must have positive area.")
    e_pdf = e_pdf / e_norm
    a_pdf = a_pdf / a_norm

    angular_expectation = []
    for energy, energy_weight in zip(energies, e_pdf):
        y_vs_angle = np.array([lookup.yield_at(float(energy), float(angle)) for angle in angles])
        _ = energy_weight
        angular_expectation.append(float(np.trapz(y_vs_angle * a_pdf, angles)))
    return float(np.trapz(np.asarray(angular_expectation) * e_pdf, energies))


def _issue(material: str, projectile: str, message: str, severity: str) -> dict[str, Any]:
    return {"material": material, "projectile": projectile, "severity": severity, "message": message}


def _parse_float_list(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate and interpolate SRIM/TRIM sputter-yield tables.")
    parser.add_argument("--srim-csv", type=Path, default=DEFAULT_SRIM_TEMPLATE)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--material", type=str)
    parser.add_argument("--projectile", type=str, default="Ar+")
    parser.add_argument("--energy-eV", type=float)
    parser.add_argument("--angle-deg", type=float, default=0.0)
    parser.add_argument("--grid-energies-eV", type=str, default=None, help="Comma-separated energies for evaluated grid.")
    parser.add_argument("--grid-angles-deg", type=str, default=None, help="Comma-separated angles for evaluated grid.")
    parser.add_argument("--fit-threshold-power", action="store_true")
    parser.add_argument("--viennaps-prior", action="store_true", help="Convert threshold-power fit to native sputter priors.")
    parser.add_argument("--reference-energy-eV", type=float, default=100.0)
    parser.add_argument("--beta-reference", type=float, default=0.10)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-yaml", type=Path)
    parser.add_argument("--output-json", type=Path)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    df = load_srim_yield_table(args.srim_csv)
    payload: Any = None

    if args.summary:
        summary = summarize_srim_table(df)
        print(summary.to_string(index=False))
        if args.output_csv:
            save_dataframe(summary, args.output_csv)
    if args.validate:
        payload = validate_srim_yield_table(df)
        print(json.dumps(payload, indent=2))
    if args.material and args.energy_eV is not None:
        lookup = build_lookup(df, args.material, args.projectile)
        payload = {
            "material": args.material,
            "projectile": args.projectile,
            "energy_eV": float(args.energy_eV),
            "incidence_angle_deg": float(args.angle_deg),
            "sputter_yield_atoms_per_ion": lookup.yield_at(args.energy_eV, args.angle_deg),
            "source": str(Path(args.srim_csv).resolve()),
        }
        print(json.dumps(payload, indent=2))
    if args.material and args.grid_energies_eV and args.grid_angles_deg:
        lookup = build_lookup(df, args.material, args.projectile)
        grid = lookup.evaluate_grid(_parse_float_list(args.grid_energies_eV), _parse_float_list(args.grid_angles_deg))
        print(grid.to_string(index=False))
        if args.output_csv:
            save_dataframe(grid, args.output_csv)
    if args.material and args.fit_threshold_power:
        payload = fit_threshold_power_law(df, args.material, args.projectile, angle_deg=float(args.angle_deg))
        if args.viennaps_prior:
            payload = fit_to_viennaps_sputter_prior(
                payload,
                reference_energy_eV=float(args.reference_energy_eV),
                beta_reference=float(args.beta_reference),
            )
        print(json.dumps(payload, indent=2))
    if args.output_json and payload is not None:
        write_json(payload, args.output_json)
    if args.output_yaml and payload is not None:
        write_yaml(payload, args.output_yaml)
    if not any([args.summary, args.validate, args.material]):
        print(f"Loaded {len(df)} populated SRIM sputter-yield rows from {Path(args.srim_csv).resolve()}")


if __name__ == "__main__":
    main()
