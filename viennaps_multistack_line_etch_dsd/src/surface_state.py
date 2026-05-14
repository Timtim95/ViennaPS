from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .io_utils import PROJECT_ROOT, ensure_directory, load_yaml, save_dataframe, write_yaml
    from .physics_confidence import default_physics_confidence, validate_physics_confidence
except ImportError:  # pragma: no cover
    from io_utils import PROJECT_ROOT, ensure_directory, load_yaml, save_dataframe, write_yaml
    from physics_confidence import default_physics_confidence, validate_physics_confidence


DEFAULT_SCHEMA = PROJECT_ROOT / "config" / "surface_state_schema.yaml"
STATE_COLUMNS = [
    "polymer_surface_fraction",
    "fluorinated_fraction",
    "oxidized_fraction",
    "adsorbed_neutral_fraction",
    "ion_activated_fraction",
    "local_passivation_thickness_proxy_nm",
    "charging_sheath_correction",
    "surface_temperature_C",
]


def load_surface_state_schema(path: Path | str = DEFAULT_SCHEMA) -> dict[str, Any]:
    return load_yaml(path)


def material_id_label_map(material_legend_yaml: Path | str | None) -> dict[int, str]:
    if not material_legend_yaml:
        return {}
    path = Path(material_legend_yaml)
    if not path.exists():
        return {}
    legend = load_yaml(path)
    output: dict[int, str] = {}
    for entry in legend.get("materials", []):
        try:
            output[int(entry["material_id"])] = str(entry.get("label", entry.get("enum_name", entry["material_id"])))
        except Exception:
            continue
    return output


def validate_surface_state_dataframe(df: pd.DataFrame, *, strict: bool = False) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    required = {"case_id", "material_label", "transport_region", "source", "confidence", *STATE_COLUMNS}
    missing = sorted(required - set(df.columns))
    for column in missing:
        issues.append({"severity": "error", "message": f"missing_column:{column}"})
    if "confidence" in df.columns:
        invalid = df[(df["confidence"].astype(float) < 0.0) | (df["confidence"].astype(float) > 1.0)]
        if not invalid.empty:
            issues.append({"severity": "error", "message": "confidence_outside_0_1"})
    for column in STATE_COLUMNS:
        if column in df.columns and column not in {"charging_sheath_correction", "surface_temperature_C"}:
            values = pd.to_numeric(df[column], errors="coerce")
            if (values.dropna() < 0.0).any():
                issues.append({"severity": "warning", "message": f"negative_proxy_value:{column}"})
    if strict and any(issue["severity"] == "error" for issue in issues):
        raise ValueError(f"Invalid surface-state dataframe: {issues}")
    return issues


def surface_state_from_transport_samples(
    samples_df: pd.DataFrame,
    *,
    case_id: str = "",
    material_labels: dict[int, str] | None = None,
) -> pd.DataFrame:
    """Build observational surface-state proxies from native transport samples.

    These proxies explain local exposure balance; they are not passed back into
    ViennaPS and must not be interpreted as calibrated surface coverages.
    """

    if samples_df.empty:
        return pd.DataFrame(columns=["case_id", "material_label", "transport_region", *STATE_COLUMNS])

    df = samples_df.copy()
    labels = material_labels or {}
    if "MaterialIds" in df.columns:
        material_ids = pd.to_numeric(df["MaterialIds"], errors="coerce").fillna(-1).astype(int)
        df["material_label"] = [labels.get(int(mid), f"material_{int(mid)}") for mid in material_ids]
    elif "material_label" not in df.columns:
        df["material_label"] = "unknown"
    if "transport_region" not in df.columns:
        df["transport_region"] = "unclassified"
    for field in ["ionSputterFlux", "ionEnhancedFlux", "ionpeFlux", "etchantFlux", "polyFlux", "transport_region_confidence"]:
        if field not in df.columns:
            df[field] = 0.0
        df[field] = pd.to_numeric(df[field], errors="coerce").fillna(0.0)

    rows: list[dict[str, Any]] = []
    for (material_label, region), group in df.groupby(["material_label", "transport_region"], dropna=False):
        ion_sputter = float(group["ionSputterFlux"].mean())
        ion_enhanced = float(group["ionEnhancedFlux"].mean())
        ion_total = float((group["ionSputterFlux"] + group["ionEnhancedFlux"] + group["ionpeFlux"]).mean())
        etchant = float(group["etchantFlux"].mean())
        polymer = float(group["polyFlux"].mean())
        confidence = float(np.clip(group["transport_region_confidence"].mean(), 0.0, 1.0))
        denom_all = max(ion_total + etchant + polymer, 1.0e-12)
        denom_poly = max(polymer + ion_sputter + ion_enhanced, 1.0e-12)
        denom_etch = max(etchant + polymer, 1.0e-12)
        polymer_fraction = float(np.clip(polymer / denom_poly, 0.0, 1.0))
        fluorinated_fraction = float(np.clip(etchant / denom_etch, 0.0, 1.0))
        ion_activated_fraction = float(np.clip(ion_enhanced / denom_all, 0.0, 1.0))
        adsorbed_neutral_fraction = float(np.clip(etchant / denom_all, 0.0, 1.0))
        oxidized_fraction = _oxidized_fraction_prior(str(material_label))
        confidence_record = default_physics_confidence(
            "prior",
            notes=[
                "Surface-state values are observational proxies derived from native calculateFlux samples.",
                "They do not force geometry or replace ViennaPS coverage calculations.",
            ],
            overrides={
                "physical_basis": "medium",
                "experimental_validation": "none",
                "extrapolation_risk": "high",
            },
        )
        rows.append(
            {
                "case_id": case_id,
                "material_label": str(material_label),
                "transport_region": str(region),
                "sample_count": int(len(group)),
                "polymer_surface_fraction": polymer_fraction,
                "fluorinated_fraction": fluorinated_fraction,
                "oxidized_fraction": oxidized_fraction,
                "adsorbed_neutral_fraction": adsorbed_neutral_fraction,
                "ion_activated_fraction": ion_activated_fraction,
                "local_passivation_thickness_proxy_nm": polymer_fraction,
                "charging_sheath_correction": np.nan,
                "surface_temperature_C": np.nan,
                "mean_ion_sputter_flux": ion_sputter,
                "mean_ion_enhanced_flux": ion_enhanced,
                "mean_etchant_flux": etchant,
                "mean_polymer_flux": polymer,
                "confidence": confidence,
                "source": "native Process.calculateFlux transport samples",
                "interpretation_status": "observational_proxy_not_geometry_forcing",
                "physics_confidence_physical_basis": confidence_record["physical_basis"],
                "physics_confidence_experimental_validation": confidence_record["experimental_validation"],
                "physics_confidence_calibration_status": confidence_record["calibration_status"],
                "physics_confidence_extrapolation_risk": confidence_record["extrapolation_risk"],
                "physics_confidence_notes": " | ".join(confidence_record["notes"]),
            }
        )
    return pd.DataFrame(rows)


def write_surface_state_outputs(
    *,
    transport_samples_csv: Path | str,
    output_dir: Path | str,
    case_id: str = "",
    material_legend_yaml: Path | str | None = None,
) -> dict[str, str]:
    output = ensure_directory(output_dir)
    samples = pd.read_csv(transport_samples_csv)
    state_df = surface_state_from_transport_samples(
        samples,
        case_id=case_id,
        material_labels=material_id_label_map(material_legend_yaml),
    )
    issues = validate_surface_state_dataframe(state_df)
    state_csv = output / "surface_state_observables.csv"
    summary_yaml = output / "surface_state_summary.yaml"
    manifest_yaml = output / "surface_state_manifest.yaml"
    save_dataframe(state_df, state_csv)
    summary = summarize_surface_state(state_df)
    write_yaml(summary, summary_yaml)
    write_yaml(
        {
            "mode": "surface_state_observational_interface",
            "case_id": case_id,
            "schema": str(DEFAULT_SCHEMA.resolve()),
            "source_transport_samples_csv": str(Path(transport_samples_csv).resolve()),
            "source_material_legend_yaml": str(Path(material_legend_yaml).resolve()) if material_legend_yaml else "",
            "outputs": {
                "surface_state_observables_csv": str(state_csv.resolve()),
                "surface_state_summary_yaml": str(summary_yaml.resolve()),
            },
            "validation_issues": issues,
            "guardrails": [
                "Surface-state values are exported for explanation and calibration only.",
                "They are not applied as geometry forcing.",
                "Charging/sheath and surface-temperature fields are placeholders.",
            ],
        },
        manifest_yaml,
    )
    return {
        "surface_state_observables_csv": str(state_csv.resolve()),
        "surface_state_summary_yaml": str(summary_yaml.resolve()),
        "surface_state_manifest_yaml": str(manifest_yaml.resolve()),
    }


def write_surface_state_outputs_from_run_dir(run_dir: Path | str, *, case_id: str = "") -> dict[str, str]:
    run_path = Path(run_dir)
    transport_samples = run_path / "transport_observables" / "transport_samples_enriched.csv"
    if not transport_samples.exists():
        summary = load_yaml(run_path / "pcm_endpoint_summary.yaml")
        transport_samples = Path(summary["outputs"]["final_flux_outputs"]["pcm_flux_samples_csv"])
    legend = run_path / "material_id_legend.yaml"
    return write_surface_state_outputs(
        transport_samples_csv=transport_samples,
        output_dir=run_path / "surface_state",
        case_id=case_id or run_path.name,
        material_legend_yaml=legend if legend.exists() else None,
    )


def summarize_surface_state(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {"mode": "surface_state_summary", "row_count": 0, "materials": {}, "guardrail": "not_geometry_forcing"}
    materials: dict[str, Any] = {}
    for material, group in df.groupby("material_label", dropna=False):
        materials[str(material)] = {
            "regions": int(group["transport_region"].nunique()),
            "sample_count": int(group["sample_count"].sum()),
            "polymer_surface_fraction_mean": float(group["polymer_surface_fraction"].mean()),
            "fluorinated_fraction_mean": float(group["fluorinated_fraction"].mean()),
            "ion_activated_fraction_mean": float(group["ion_activated_fraction"].mean()),
            "confidence_mean": float(group["confidence"].mean()),
        }
    return {
        "mode": "surface_state_summary",
        "row_count": int(len(df)),
        "materials": materials,
        "guardrail": "surface_state_is_observational_not_geometry_forcing",
    }


def _oxidized_fraction_prior(material_label: str) -> float:
    text = material_label.upper()
    if "OXIDE" in text or "SIO2" in text:
        return 1.0
    if "SIARC" in text or "ARC" in text:
        return 0.45
    if "SILICON" in text or text == "SI":
        return 0.15
    if "SOC" in text or text == "C":
        return 0.05
    return 0.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export observational surface-state proxies from native transport outputs.")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--transport-samples", type=Path, default=None)
    parser.add_argument("--material-legend", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--case-id", type=str, default="")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.run_dir:
        outputs = write_surface_state_outputs_from_run_dir(args.run_dir, case_id=args.case_id)
    elif args.transport_samples:
        if args.output_dir is None:
            raise ValueError("--output-dir is required with --transport-samples")
        outputs = write_surface_state_outputs(
            transport_samples_csv=args.transport_samples,
            output_dir=args.output_dir,
            case_id=args.case_id,
            material_legend_yaml=args.material_legend,
        )
    else:
        raise ValueError("Provide either --run-dir or --transport-samples.")
    print("Surface-state outputs written:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
