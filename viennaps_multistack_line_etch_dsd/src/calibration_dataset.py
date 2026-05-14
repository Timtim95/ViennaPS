from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from data_ingestion import validate_etch_data, validate_profile_data
from process_surrogate import normalize_recipe


DEFAULT_PUBLIC_WEIGHTS = {
    "A": 0.65,
    "B": 0.40,
    "C": 0.20,
    "D": 0.08,
}

DEFAULT_USER_WEIGHTS = {
    "user_etch_rate": 1.00,
    "user_profile": 0.95,
    "user_oes": 0.90,
}


@dataclass
class PreparedTarget:
    X: np.ndarray
    y: np.ndarray
    sample_weight: np.ndarray
    dataframe: pd.DataFrame
    feature_columns: list[str]


class CalibrationDataset:
    base_feature_columns = ["N2", "CHF3_CF4_ratio", "RF_power", "pressure_mTorr", "Ar", "bias"]
    normalized_feature_columns = ["N2_norm", "ratio_norm", "RF_norm", "pressure_norm", "Ar_norm", "bias_norm"]
    interaction_feature_columns = [
        "bias_x_Ar",
        "pressure_x_bias",
        "CHF3_CF4_ratio_x_N2",
        "pressure_x_CHF3_CF4_ratio",
        "RF_x_bias",
    ]
    target_columns = [
        "oxide_etch_rate_nm_min",
        "silicon_etch_rate_nm_min",
        "mask_etch_rate_nm_min",
        "selectivity",
        "sidewall_angle_deg",
        "silicon_recess_nm",
        "microtrench_depth_nm",
    ]

    def __init__(self, coeffs: dict[str, Any], registry_df: pd.DataFrame | None = None):
        self.coeffs = coeffs
        self.registry_df = registry_df.copy() if registry_df is not None else None
        self.frames: list[pd.DataFrame] = []

    def add_public_prior(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = self._prepare_etch_like_dataframe(df, data_tag="public_prior")
        self.frames.append(prepared)
        return prepared

    def add_user_etch_rate(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = self._prepare_etch_like_dataframe(df, data_tag="user_etch_rate")
        self.frames.append(prepared)
        return prepared

    def add_user_profile(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = validate_profile_data(df)
        prepared["data_tag"] = "user_profile"
        prepared["source_quality"] = prepared.get("source_quality", pd.Series(index=prepared.index, dtype="object")).fillna("user")
        prepared["source_weight"] = DEFAULT_USER_WEIGHTS["user_profile"]
        self.frames.append(prepared)
        return prepared

    def add_user_oes(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = df.copy()
        if "source_id" not in prepared.columns:
            prepared["source_id"] = [f"user_oes_{idx:04d}" for idx in range(len(prepared))]
        prepared["data_tag"] = "user_oes"
        prepared["source_quality"] = prepared.get("source_quality", pd.Series(index=prepared.index, dtype="object")).fillna("user")
        prepared["source_weight"] = DEFAULT_USER_WEIGHTS["user_oes"]
        self.frames.append(prepared)
        return prepared

    def combined_dataframe(self) -> pd.DataFrame:
        if not self.frames:
            return pd.DataFrame()
        return pd.concat(self.frames, ignore_index=True, sort=False)

    def prepare_feature_target_frame(self) -> pd.DataFrame:
        combined = self.combined_dataframe()
        if combined.empty:
            feature_columns = self.base_feature_columns + self.normalized_feature_columns + self.interaction_feature_columns + self.target_columns
            return pd.DataFrame(columns=["source_id", "data_tag", "source_weight", *feature_columns])
        return combined.copy()

    def prepare_X_y_arrays(self, target_column: str, feature_columns: list[str] | None = None) -> PreparedTarget:
        feature_columns = feature_columns or (self.base_feature_columns + self.normalized_feature_columns + self.interaction_feature_columns)
        frame = self.prepare_feature_target_frame()
        if frame.empty:
            return PreparedTarget(
                X=np.empty((0, len(feature_columns))),
                y=np.empty((0,)),
                sample_weight=np.empty((0,)),
                dataframe=frame,
                feature_columns=feature_columns,
            )

        required_columns = feature_columns + [target_column, "source_weight"]
        working = frame.copy()
        for column in required_columns:
            if column not in working.columns:
                working[column] = np.nan

        valid_mask = working[target_column].notna()
        for column in feature_columns:
            valid_mask &= working[column].notna()

        working = working.loc[valid_mask].copy()
        if working.empty:
            return PreparedTarget(
                X=np.empty((0, len(feature_columns))),
                y=np.empty((0,)),
                sample_weight=np.empty((0,)),
                dataframe=working,
                feature_columns=feature_columns,
            )

        return PreparedTarget(
            X=working[feature_columns].to_numpy(dtype=float),
            y=working[target_column].to_numpy(dtype=float),
            sample_weight=working["source_weight"].fillna(0.1).to_numpy(dtype=float),
            dataframe=working,
            feature_columns=feature_columns,
        )

    def _merge_registry_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.registry_df is None or "source_id" not in df.columns or "source_id" not in self.registry_df.columns:
            return df
        registry_columns = [column for column in self.registry_df.columns if column != "source_id"]
        if not registry_columns:
            return df
        registry_subset = self.registry_df[["source_id", *registry_columns]].drop_duplicates(subset=["source_id"])
        merged = df.merge(registry_subset, on="source_id", how="left", suffixes=("", "_registry"))
        for column in registry_columns:
            registry_column = f"{column}_registry"
            if registry_column not in merged.columns:
                continue
            if column in merged.columns:
                merged[column] = merged[column].combine_first(merged[registry_column])
            else:
                merged[column] = merged[registry_column]
            merged = merged.drop(columns=[registry_column])
        return merged

    def _prepare_etch_like_dataframe(self, df: pd.DataFrame, data_tag: str) -> pd.DataFrame:
        prepared = validate_etch_data(df)
        if "source_id" not in prepared.columns:
            prepared["source_id"] = [f"{data_tag}_{idx:04d}" for idx in range(len(prepared))]
        prepared = self._merge_registry_metadata(prepared)
        prepared["data_tag"] = data_tag
        if "source_quality" not in prepared.columns:
            prepared["source_quality"] = np.nan
        if data_tag.startswith("user_"):
            prepared["source_quality"] = prepared["source_quality"].fillna("user")
        prepared = self._add_standard_features(prepared)
        prepared["source_weight"] = prepared.apply(self._assign_source_weight, axis=1)
        return prepared

    def _add_standard_features(self, df: pd.DataFrame) -> pd.DataFrame:
        working = df.copy()

        def coalesce(columns: list[str]) -> pd.Series:
            series = pd.Series(np.nan, index=working.index, dtype=float)
            for column in columns:
                if column not in working.columns:
                    continue
                numeric = pd.to_numeric(working[column], errors="coerce")
                series = series.where(series.notna(), numeric)
            return series

        working["N2"] = coalesce(["N2", "N2_sccm"])
        working["CHF3_CF4_ratio"] = coalesce(["CHF3_CF4_ratio"])
        working["RF_power"] = coalesce(["RF_power", "RF_power_W"])
        working["pressure_mTorr"] = coalesce(["pressure_mTorr"])
        working["Ar"] = coalesce(["Ar", "Ar_sccm"])
        working["bias"] = coalesce(["bias", "bias_power_W", "dc_bias_V"])
        working["dc_bias_V"] = coalesce(["dc_bias_V"])

        if "mask_etch_rate_nm_min" not in working.columns:
            working["mask_etch_rate_nm_min"] = np.nan
        if "selectivity" not in working.columns:
            working["selectivity"] = np.nan
        working["mask_etch_rate_nm_min"] = working["mask_etch_rate_nm_min"].where(
            working["mask_etch_rate_nm_min"].notna(),
            working[["sicarc_etch_rate_nm_min", "soc_etch_rate_nm_min", "photoresist_etch_rate_nm_min"]].mean(axis=1, skipna=True),
        )
        working["selectivity"] = working["selectivity"].where(
            working["selectivity"].notna(),
            coalesce(["oxide_to_silicon_selectivity", "oxide_to_sicarc_selectivity", "oxide_to_soc_selectivity"]),
        )

        norms = []
        for _, row in working.iterrows():
            if any(pd.isna(row[column]) for column in self.base_feature_columns):
                norms.append({name: np.nan for name in self.normalized_feature_columns})
                continue
            norm_row = normalize_recipe(
                {
                    "N2": float(row["N2"]),
                    "CHF3_CF4_ratio": float(row["CHF3_CF4_ratio"]),
                    "RF_power": float(row["RF_power"]),
                    "pressure_mTorr": float(row["pressure_mTorr"]),
                    "Ar": float(row["Ar"]),
                    "bias": float(row["bias"]),
                },
                self.coeffs,
            )
            norms.append(
                {
                    "N2_norm": norm_row["N2_norm"],
                    "ratio_norm": norm_row["ratio_norm"],
                    "RF_norm": norm_row["RF_norm"],
                    "pressure_norm": norm_row["pressure_norm"],
                    "Ar_norm": norm_row["Ar_norm"],
                    "bias_norm": norm_row["bias_norm"],
                }
            )

        norm_df = pd.DataFrame(norms, index=working.index, columns=self.normalized_feature_columns)
        working = pd.concat([working, norm_df], axis=1)

        working["bias_x_Ar"] = working["bias_norm"] * working["Ar_norm"]
        working["pressure_x_bias"] = working["pressure_norm"] * working["bias_norm"]
        working["CHF3_CF4_ratio_x_N2"] = working["ratio_norm"] * working["N2_norm"]
        working["pressure_x_CHF3_CF4_ratio"] = working["pressure_norm"] * working["ratio_norm"]
        working["RF_x_bias"] = working["RF_norm"] * working["bias_norm"]
        return working

    def _assign_source_weight(self, row: pd.Series) -> float:
        data_tag = str(row.get("data_tag", "public_prior"))
        if data_tag in DEFAULT_USER_WEIGHTS:
            return DEFAULT_USER_WEIGHTS[data_tag]

        quality = str(row.get("source_quality", "C")).strip().upper() or "C"
        weight = DEFAULT_PUBLIC_WEIGHTS.get(quality, DEFAULT_PUBLIC_WEIGHTS["C"])
        has_numeric_data = any(
            pd.notna(row.get(column))
            for column in [
                "oxide_etch_rate_nm_min",
                "silicon_etch_rate_nm_min",
                "mask_etch_rate_nm_min",
                "sidewall_angle_deg",
                "silicon_recess_nm",
                "microtrench_depth_nm",
            ]
        )
        if not has_numeric_data:
            weight *= 0.5
        return float(weight)
