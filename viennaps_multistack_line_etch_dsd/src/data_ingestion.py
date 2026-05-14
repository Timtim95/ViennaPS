from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from io_utils import save_dataframe


ETCH_NUMERIC_COLUMNS = [
    "CF4_sccm",
    "CHF3_sccm",
    "Ar_sccm",
    "N2_sccm",
    "O2_sccm",
    "CHF3_CF4_ratio",
    "pressure_mTorr",
    "RF_power_W",
    "bias_power_W",
    "dc_bias_V",
    "temperature_C",
    "oxide_etch_rate_nm_min",
    "silicon_etch_rate_nm_min",
    "sicarc_etch_rate_nm_min",
    "soc_etch_rate_nm_min",
    "photoresist_etch_rate_nm_min",
    "oxide_to_silicon_selectivity",
    "oxide_to_sicarc_selectivity",
    "oxide_to_soc_selectivity",
    "sidewall_angle_deg",
    "bottom_cd_nm",
    "top_cd_nm",
    "silicon_recess_nm",
    "microtrench_depth_nm",
]

PROFILE_NUMERIC_COLUMNS = ["x_nm", "z_nm", "scale_bar_nm"]


def load_registry(path: Path | str) -> pd.DataFrame:
    return pd.read_csv(path)


def load_etch_data(path: Path | str) -> pd.DataFrame:
    return pd.read_csv(path)


def load_profile_data(path: Path | str) -> pd.DataFrame:
    return pd.read_csv(path)


def _ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    working = df.copy()
    for column in columns:
        if column not in working.columns:
            working[column] = pd.NA
    return working


def _coerce_numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    working = df.copy()
    for column in columns:
        if column in working.columns:
            working[column] = pd.to_numeric(working[column], errors="coerce")
    return working


def _row_issue_list(row: pd.Series, checks: dict[str, bool]) -> str:
    issues = [message for message, condition in checks.items() if condition]
    return "; ".join(issues)


def validate_etch_data(df: pd.DataFrame) -> pd.DataFrame:
    working = _ensure_columns(df, ["source_id", "data_id", "chemistry", *ETCH_NUMERIC_COLUMNS, "notes"])
    working = _coerce_numeric_columns(working, ETCH_NUMERIC_COLUMNS)
    if "source_id" not in df.columns:
        working["source_id"] = [f"missing_source_{idx:04d}" for idx in range(len(working))]
    if "data_id" not in df.columns:
        working["data_id"] = [f"row_{idx:04d}" for idx in range(len(working))]

    if "chemistry" in working.columns:
        working["chemistry"] = working["chemistry"].fillna("").astype(str).str.strip()

    ratio_missing = working["CHF3_CF4_ratio"].isna()
    has_flows = working["CHF3_sccm"].notna() & working["CF4_sccm"].notna()
    safe_cf4 = has_flows & (working["CF4_sccm"] != 0)
    working.loc[ratio_missing & safe_cf4, "CHF3_CF4_ratio"] = (
        working.loc[ratio_missing & safe_cf4, "CHF3_sccm"] / working.loc[ratio_missing & safe_cf4, "CF4_sccm"]
    )

    if "mask_etch_rate_nm_min" not in working.columns:
        mask_rate_sources = ["sicarc_etch_rate_nm_min", "soc_etch_rate_nm_min", "photoresist_etch_rate_nm_min"]
        working["mask_etch_rate_nm_min"] = working[mask_rate_sources].mean(axis=1, skipna=True)

    if "selectivity" not in working.columns:
        working["selectivity"] = pd.NA

    oxide_and_silicon = working["oxide_etch_rate_nm_min"].notna() & working["silicon_etch_rate_nm_min"].notna()
    safe_silicon = oxide_and_silicon & (working["silicon_etch_rate_nm_min"] != 0)
    working.loc[working["oxide_to_silicon_selectivity"].isna() & safe_silicon, "oxide_to_silicon_selectivity"] = (
        working.loc[working["oxide_to_silicon_selectivity"].isna() & safe_silicon, "oxide_etch_rate_nm_min"]
        / working.loc[working["oxide_to_silicon_selectivity"].isna() & safe_silicon, "silicon_etch_rate_nm_min"]
    )
    working.loc[working["selectivity"].isna(), "selectivity"] = working["oxide_to_silicon_selectivity"]

    for mask_column, selectivity_column in [
        ("sicarc_etch_rate_nm_min", "oxide_to_sicarc_selectivity"),
        ("soc_etch_rate_nm_min", "oxide_to_soc_selectivity"),
    ]:
        valid_mask = working["oxide_etch_rate_nm_min"].notna() & working[mask_column].notna() & (working[mask_column] != 0)
        working.loc[working[selectivity_column].isna() & valid_mask, selectivity_column] = (
            working.loc[working[selectivity_column].isna() & valid_mask, "oxide_etch_rate_nm_min"]
            / working.loc[working[selectivity_column].isna() & valid_mask, mask_column]
        )

    working["missing_chemistry"] = working["chemistry"].eq("")
    working["missing_pressure_or_power"] = (
        working["pressure_mTorr"].isna()
        | working["RF_power_W"].isna()
        | (working["bias_power_W"].isna() & working["dc_bias_V"].isna())
    )
    working["missing_rate_values"] = (
        working["oxide_etch_rate_nm_min"].isna()
        & working["silicon_etch_rate_nm_min"].isna()
        & working["mask_etch_rate_nm_min"].isna()
    )
    working["has_any_rate_data"] = ~working["missing_rate_values"]
    working["divide_by_zero_flag"] = (
        (has_flows & (working["CF4_sccm"] == 0))
        | (oxide_and_silicon & (working["silicon_etch_rate_nm_min"] == 0))
    )

    working["validation_issues"] = working.apply(
        lambda row: _row_issue_list(
            row,
            {
                "missing chemistry": bool(row["missing_chemistry"]),
                "missing pressure or power values": bool(row["missing_pressure_or_power"]),
                "missing etch-rate values": bool(row["missing_rate_values"]),
                "CHF3/CF4 ratio could not be computed because CF4_sccm is zero": bool(row["divide_by_zero_flag"]),
            },
        ),
        axis=1,
    )
    working["validation_status"] = np.where(working["validation_issues"].eq(""), "ok", "flagged")
    return working


def validate_profile_data(df: pd.DataFrame) -> pd.DataFrame:
    working = _ensure_columns(
        df,
        ["source_id", "profile_id", "x_nm", "z_nm", "material_boundary", "description", "digitized_from_image", "image_filename", "scale_bar_nm", "notes"],
    )
    working = _coerce_numeric_columns(working, PROFILE_NUMERIC_COLUMNS)
    if "source_id" not in df.columns:
        working["source_id"] = [f"missing_source_{idx:04d}" for idx in range(len(working))]
    if "profile_id" not in df.columns:
        working["profile_id"] = [f"profile_{idx:04d}" for idx in range(len(working))]

    working["missing_profile_coordinates"] = working["x_nm"].isna() | working["z_nm"].isna()
    working["missing_material_boundary"] = working["material_boundary"].fillna("").astype(str).str.strip().eq("")
    working["validation_issues"] = working.apply(
        lambda row: _row_issue_list(
            row,
            {
                "missing x/z profile coordinates": bool(row["missing_profile_coordinates"]),
                "missing material boundary tag": bool(row["missing_material_boundary"]),
            },
        ),
        axis=1,
    )
    working["validation_status"] = np.where(working["validation_issues"].eq(""), "ok", "flagged")
    return working


def summarize_available_data(df: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
    }
    if "source_id" in df.columns:
        summary["unique_sources"] = int(df["source_id"].nunique(dropna=True))
    if "validation_status" in df.columns:
        summary["validation_status_counts"] = {str(k): int(v) for k, v in df["validation_status"].value_counts(dropna=False).to_dict().items()}
    if "chemistry" in df.columns:
        summary["rows_with_chemistry"] = int(df["chemistry"].fillna("").astype(str).str.strip().ne("").sum())
    if "oxide_etch_rate_nm_min" in df.columns:
        summary["rows_with_oxide_rate"] = int(df["oxide_etch_rate_nm_min"].notna().sum())
    if "silicon_etch_rate_nm_min" in df.columns:
        summary["rows_with_silicon_rate"] = int(df["silicon_etch_rate_nm_min"].notna().sum())
    if "mask_etch_rate_nm_min" in df.columns:
        summary["rows_with_mask_rate"] = int(df["mask_etch_rate_nm_min"].notna().sum())
    if "sidewall_angle_deg" in df.columns:
        summary["rows_with_profile_response"] = int(df["sidewall_angle_deg"].notna().sum())
    if "x_nm" in df.columns and "z_nm" in df.columns:
        summary["rows_with_coordinates"] = int((df["x_nm"].notna() & df["z_nm"].notna()).sum())
    return summary


def write_cleaned_dataset(df: pd.DataFrame, output_path: Path | str) -> None:
    save_dataframe(df, output_path)


def _print_summary(title: str, summary: dict[str, Any]) -> None:
    print(title)
    print(yaml.safe_dump(summary, sort_keys=False).strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Load, validate, and summarize literature or user calibration datasets.")
    parser.add_argument("--registry", type=str, default=None, help="Optional public data registry CSV.")
    parser.add_argument("--etch-data", type=str, default=None, help="Optional extracted etch-data CSV.")
    parser.add_argument("--profile-data", type=str, default=None, help="Optional extracted profile-data CSV.")
    parser.add_argument("--output", type=str, default=None, help="Optional cleaned CSV output path.")
    parser.add_argument("--summary", action="store_true", help="Print a compact dataset summary.")
    args = parser.parse_args()

    cleaned_df: pd.DataFrame | None = None
    if args.registry:
        registry_df = load_registry(args.registry)
        if args.summary:
            _print_summary("registry_summary", summarize_available_data(registry_df))

    if args.etch_data:
        etch_df = validate_etch_data(load_etch_data(args.etch_data))
        cleaned_df = etch_df
        if args.summary:
            _print_summary("etch_data_summary", summarize_available_data(etch_df))

    if args.profile_data:
        profile_df = validate_profile_data(load_profile_data(args.profile_data))
        cleaned_df = profile_df
        if args.summary:
            _print_summary("profile_data_summary", summarize_available_data(profile_df))

    if args.output and cleaned_df is not None:
        write_cleaned_dataset(cleaned_df, args.output)
        print(f"Cleaned dataset written to {args.output}")


if __name__ == "__main__":
    main()
