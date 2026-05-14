from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .io_utils import PROJECT_ROOT, ensure_directory, load_yaml, save_dataframe, write_yaml
    from .surface_state import write_surface_state_outputs
except ImportError:  # pragma: no cover
    from io_utils import PROJECT_ROOT, ensure_directory, load_yaml, save_dataframe, write_yaml
    from surface_state import write_surface_state_outputs


TRANSPORT_FIELDS = ["ionSputterFlux", "ionEnhancedFlux", "ionpeFlux", "etchantFlux", "polyFlux"]
REGION_CONFIDENCE_DEFAULT = 0.35


def load_transport_samples(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return enrich_transport_samples(df)


def enrich_transport_samples(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    if enriched.empty:
        return enriched

    for column in ["normal_x", "normal_y", "normal_z"]:
        if column not in enriched.columns:
            enriched[column] = 0.0

    nx = enriched["normal_x"].astype(float).to_numpy()
    ny = enriched["normal_y"].astype(float).to_numpy()
    nz = enriched["normal_z"].astype(float).to_numpy()
    norm = np.maximum(np.sqrt(nx**2 + ny**2 + nz**2), 1.0e-12)
    # Operational incidence proxy: 0 deg is horizontal upward/downward normal,
    # 90 deg is vertical sidewall-like normal. It is not a sheath solution.
    enriched["normal_angle_from_vertical_axis_deg"] = np.degrees(np.arccos(np.clip(np.abs(ny) / norm, 0.0, 1.0)))
    enriched["sidewall_like_normal_score"] = np.abs(nx) / norm
    enriched["horizontal_like_normal_score"] = np.abs(ny) / norm
    enriched["transport_region"] = [
        classify_transport_region(row._asdict()) for row in enriched.itertuples(index=False)
    ]
    enriched = add_active_field_floor_regions(enriched)
    enriched["transport_region_confidence"] = [
        transport_region_confidence(row._asdict()) for row in enriched.itertuples(index=False)
    ]
    return enriched


def classify_transport_region(row: dict[str, Any]) -> str:
    pcm_region = str(row.get("pcm_region", row.get("region", "unclassified")))
    pcm_role = str(row.get("pcm_role", "unknown"))
    side_score = abs(float(row.get("sidewall_like_normal_score", 0.0)))
    horizontal_score = abs(float(row.get("horizontal_like_normal_score", 0.0)))

    if pcm_region in {"line_top", "protected_line_top"}:
        return "line_top"
    if pcm_region in {"line_sidewall", "sidewall_or_edge"}:
        return "line_sidewall"
    if pcm_region in {"field_bottom", "near_bottom_field", "open_field_bottom"}:
        if side_score > 0.35:
            return "bottom_corner_or_foot"
        if horizontal_score > 0.55:
            return "bottom_center_or_floor"
        return "field_bottom_unresolved"
    if pcm_region in {"field_wall", "etched_field_wall"}:
        return "field_sidewall"
    if pcm_region in {"field_top_or_shoulder", "open_field_top"}:
        if side_score > 0.35:
            return "shoulder_or_corner"
        return "field_top_or_shoulder"
    if "open" in pcm_role:
        return "open_field"
    return "unclassified"


def add_active_field_floor_regions(df: pd.DataFrame) -> pd.DataFrame:
    """Add a progress-relative floor classification for shallow etch states.

    Endpoint/deep runs can use `bottom_center_or_floor` near the Si interface.
    Early observability sweeps may not reach that depth, so this labels the
    currently deepest exposed field surface as `active_field_floor` and its
    sidewall-like edge samples as `active_floor_edge`.
    """

    if df.empty or "y_nm" not in df.columns:
        return df
    enriched = df.copy()
    candidates = enriched["transport_region"].isin(
        [
            "field_top_or_shoulder",
            "field_sidewall",
            "field_bottom_unresolved",
            "bottom_center_or_floor",
            "bottom_corner_or_foot",
            "shoulder_or_corner",
            "open_field",
        ]
    )
    if not candidates.any():
        return enriched
    y_values = enriched.loc[candidates, "y_nm"].astype(float)
    floor_threshold = float(y_values.quantile(0.25))
    floor_mask = candidates & (enriched["y_nm"].astype(float) <= floor_threshold)
    if not floor_mask.any():
        return enriched
    side_score = enriched["sidewall_like_normal_score"].astype(float)
    horizontal_score = enriched["horizontal_like_normal_score"].astype(float)
    edge_mask = floor_mask & (side_score > 0.35)
    center_mask = floor_mask & (horizontal_score >= 0.35) & ~edge_mask
    unresolved_mask = floor_mask & ~edge_mask & ~center_mask
    enriched.loc[center_mask, "transport_region"] = "active_field_floor"
    enriched.loc[edge_mask, "transport_region"] = "active_floor_edge"
    enriched.loc[unresolved_mask, "transport_region"] = "active_field_floor_unresolved"
    return enriched


def transport_region_confidence(row: dict[str, Any]) -> float:
    base = float(row.get("region_confidence", REGION_CONFIDENCE_DEFAULT) or REGION_CONFIDENCE_DEFAULT)
    region = classify_transport_region(row)
    if region == "unclassified":
        return min(base, 0.25)
    if region.endswith("_unresolved"):
        return min(base, 0.45)
    return float(np.clip(base, 0.0, 1.0))


def summarize_transport_observables(samples_df: pd.DataFrame, *, case_id: str = "") -> pd.DataFrame:
    if samples_df.empty:
        return pd.DataFrame()
    enriched = enrich_transport_samples(samples_df)
    fields = [field for field in TRANSPORT_FIELDS if field in enriched.columns]
    rows: list[dict[str, Any]] = []
    group_columns = ["transport_region"]
    for region, region_df in enriched.groupby(group_columns[0], dropna=False):
        for field in fields:
            values = region_df[field].dropna().astype(float)
            if values.empty:
                continue
            rows.append(
                {
                    "case_id": case_id,
                    "observable_class": "transport",
                    "observable": field,
                    "region": str(region),
                    "units": "native_operational_flux_units",
                    "count": int(values.size),
                    "value_mean": float(values.mean()),
                    "value_median": float(values.median()),
                    "value_p05": float(values.quantile(0.05)),
                    "value_p95": float(values.quantile(0.95)),
                    "value_min": float(values.min()),
                    "value_max": float(values.max()),
                    "value_std": float(values.std(ddof=0)),
                    "confidence": float(region_df["transport_region_confidence"].mean()),
                    "source": "native Process.calculateFlux() mesh samples",
                    "interpretation_status": "operational_observable_not_verified_physical_units",
                }
            )
    return pd.DataFrame(rows)


def transport_ratio_observables(summary_df: pd.DataFrame, *, case_id: str = "") -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if summary_df.empty:
        return pd.DataFrame(rows)

    def mean_value(field: str, region: str) -> float:
        match = summary_df[(summary_df["observable"] == field) & (summary_df["region"] == region)]
        if match.empty:
            return float("nan")
        return float(match["value_mean"].iloc[0])

    def confidence(field: str, *regions: str) -> float:
        match = summary_df[(summary_df["observable"] == field) & (summary_df["region"].isin(regions))]
        if match.empty:
            return 0.0
        return float(match["confidence"].mean())

    ratio_specs = [
        ("bottom_to_sidewall", "bottom_center_or_floor", "line_sidewall"),
        ("active_floor_to_sidewall", "active_field_floor", "line_sidewall"),
        ("corner_to_floor", "bottom_corner_or_foot", "bottom_center_or_floor"),
        ("active_edge_to_floor", "active_floor_edge", "active_field_floor"),
        ("shoulder_to_floor", "shoulder_or_corner", "bottom_center_or_floor"),
        ("shoulder_to_active_floor", "shoulder_or_corner", "active_field_floor"),
    ]
    for field in [field for field in TRANSPORT_FIELDS if field in set(summary_df["observable"])]:
        for ratio_name, numerator_region, denominator_region in ratio_specs:
            numerator = mean_value(field, numerator_region)
            denominator = mean_value(field, denominator_region)
            if not _finite(numerator) or not _finite(denominator) or abs(denominator) < 1.0e-12:
                value = float("nan")
            else:
                value = numerator / denominator
            rows.append(
                {
                    "case_id": case_id,
                    "observable_class": "transport_ratio",
                    "observable": f"{field}_{ratio_name}",
                    "numerator_region": numerator_region,
                    "denominator_region": denominator_region,
                    "units": "ratio",
                    "value": value,
                    "confidence": confidence(field, numerator_region, denominator_region),
                    "source": "derived from native transport observable summaries",
                    "interpretation_status": "operational_ratio_for_audit",
                }
            )
    return pd.DataFrame(rows)


def write_transport_observable_outputs(
    *,
    flux_samples_csv: Path | str,
    output_dir: Path | str,
    case_id: str = "",
    material_legend_yaml: Path | str | None = None,
) -> dict[str, str]:
    output = ensure_directory(output_dir)
    samples = load_transport_samples(flux_samples_csv)
    enriched_path = output / "transport_samples_enriched.csv"
    summary_path = output / "transport_observables.csv"
    ratios_path = output / "transport_ratio_observables.csv"
    manifest_path = output / "transport_observables_manifest.yaml"

    summary = summarize_transport_observables(samples, case_id=case_id)
    ratios = transport_ratio_observables(summary, case_id=case_id)
    save_dataframe(samples, enriched_path)
    save_dataframe(summary, summary_path)
    save_dataframe(ratios, ratios_path)
    surface_state_outputs = write_surface_state_outputs(
        transport_samples_csv=enriched_path,
        output_dir=output.parent / "surface_state",
        case_id=case_id,
        material_legend_yaml=material_legend_yaml,
    )

    manifest = {
        "mode": "transport_observables",
        "case_id": case_id,
        "source_flux_samples_csv": str(Path(flux_samples_csv).resolve()),
        "outputs": {
            "transport_samples_enriched_csv": str(enriched_path.resolve()),
            "transport_observables_csv": str(summary_path.resolve()),
            "transport_ratio_observables_csv": str(ratios_path.resolve()),
            **surface_state_outputs,
        },
        "guardrails": [
            "Transport observables are native calculateFlux outputs or derived ratios.",
            "Flux units are operational until ViennaPS field semantics are fully audited.",
            "These outputs do not apply geometry forcing.",
            "Surface-state outputs are observational proxies derived from the same native transport samples.",
        ],
    }
    write_yaml(manifest, manifest_path)
    return {
        "transport_samples_enriched_csv": str(enriched_path.resolve()),
        "transport_observables_csv": str(summary_path.resolve()),
        "transport_ratio_observables_csv": str(ratios_path.resolve()),
        "transport_observables_manifest_yaml": str(manifest_path.resolve()),
        **surface_state_outputs,
    }


def write_transport_outputs_from_run_dir(run_dir: Path | str, *, case_id: str = "") -> dict[str, str]:
    run_path = Path(run_dir)
    summary = load_yaml(run_path / "pcm_endpoint_summary.yaml")
    flux_outputs = summary.get("outputs", {}).get("final_flux_outputs", {})
    samples_csv = flux_outputs.get("pcm_flux_samples_csv")
    if not samples_csv:
        raise FileNotFoundError(f"No final `pcm_flux_samples_csv` found in {run_path / 'pcm_endpoint_summary.yaml'}")
    return write_transport_observable_outputs(
        flux_samples_csv=samples_csv,
        output_dir=run_path / "transport_observables",
        case_id=case_id or str(summary.get("case_id", run_path.name)),
        material_legend_yaml=run_path / "material_id_legend.yaml",
    )


def _finite(value: float) -> bool:
    return value == value and math.isfinite(float(value))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standardize native transport observables from calculateFlux sample CSVs.")
    parser.add_argument("--flux-samples", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--material-legend", type=Path, default=None)
    parser.add_argument("--case-id", type=str, default="")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.run_dir:
        outputs = write_transport_outputs_from_run_dir(args.run_dir, case_id=args.case_id)
    elif args.flux_samples:
        if not args.output_dir:
            raise ValueError("--output-dir is required with --flux-samples")
        outputs = write_transport_observable_outputs(
            flux_samples_csv=args.flux_samples,
            output_dir=args.output_dir,
            case_id=args.case_id,
            material_legend_yaml=args.material_legend,
        )
    else:
        raise ValueError("Provide either --run-dir or --flux-samples.")
    print("Transport observables written:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
