from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import ensure_directory, load_yaml, save_dataframe, write_yaml


RECIPE_COLUMNS = ["N2", "CHF3_CF4_ratio", "RF_power", "pressure_mTorr", "Ar", "bias"]
NATIVE_COLUMNS = ["ionFlux", "etchantFlux", "passivationFlux", "meanEnergy_eV", "sigmaEnergy_eV", "ionExponent"]


def _is_valid_path(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return bool(str(value).strip())


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except Exception:
        return default
    return result if math.isfinite(result) else default


def _load_run_summary(row: pd.Series) -> tuple[dict[str, Any], Path | None]:
    summary_path = Path(str(row["summary_yaml"])) if "summary_yaml" in row and _is_valid_path(row["summary_yaml"]) else None
    if summary_path is not None and summary_path.exists():
        return load_yaml(summary_path), summary_path
    return {}, summary_path


def _oxide_thickness_nm(summary: dict[str, Any]) -> float:
    stack = summary.get("stack_summary", {}) if isinstance(summary, dict) else {}
    if "oxide_top_nm" in stack and "substrate_top_nm" in stack:
        return max(0.0, float(stack["oxide_top_nm"]) - float(stack["substrate_top_nm"]))
    return 120.0


def _mask_timeline_path(summary: dict[str, Any], summary_path: Path | None) -> Path | None:
    outputs = summary.get("outputs", {}) if isinstance(summary, dict) else {}
    explicit = outputs.get("pcm_mask_timeline_csv")
    if _is_valid_path(explicit):
        path = Path(str(explicit))
        return path if path.exists() else None
    if summary_path is not None:
        candidate = summary_path.parent / "pcm_mask_timeline.csv"
        return candidate if candidate.exists() else None
    return None


def _final_mask_observables(summary: dict[str, Any], summary_path: Path | None) -> tuple[dict[str, float], str, str]:
    path = _mask_timeline_path(summary, summary_path)
    if path is None:
        return {}, "mask_observables_unavailable", ""
    mask_df = pd.read_csv(path)
    if mask_df.empty:
        return {}, "mask_observables_empty", str(path.resolve())
    final_step = int(mask_df["step_index"].max()) if "step_index" in mask_df.columns else None
    final_df = mask_df[mask_df["step_index"] == final_step].copy() if final_step is not None else mask_df.copy()
    if final_df.empty:
        return {}, "mask_observables_empty", str(path.resolve())
    weights = final_df["sample_count"].astype(float) if "sample_count" in final_df.columns else pd.Series([1.0] * len(final_df))

    def weighted(column: str) -> float:
        if column not in final_df.columns:
            return float("nan")
        values = final_df[column].astype(float)
        valid = values.notna()
        if not bool(valid.any()):
            return float("nan")
        valid_weights = weights.loc[valid].astype(float)
        if float(valid_weights.sum()) <= 0.0:
            return float(values.loc[valid].mean())
        return float((values.loc[valid] * valid_weights).sum() / valid_weights.sum())

    return (
        {
            "siarc_loss_mean_nm": weighted("siarc_loss_mean_nm"),
            "soc_loss_mean_nm": weighted("soc_loss_mean_nm"),
            "total_mask_loss_mean_nm": weighted("total_mask_loss_mean_nm"),
            "siarc_remaining_mean_nm": weighted("siarc_remaining_mean_nm"),
            "soc_remaining_mean_nm": weighted("soc_remaining_mean_nm"),
            "mask_metric_confidence_mean": weighted("mask_metric_confidence"),
        },
        "observed_proxy",
        str(path.resolve()),
    )


def build_selectivity_observables(summary_csv: Path | str, *, divisor_floor_nm: float = 0.5) -> pd.DataFrame:
    summary_df = pd.read_csv(summary_csv)
    rows: list[dict[str, Any]] = []
    for _, row in summary_df.iterrows():
        summary, summary_path = _load_run_summary(row)
        oxide_thickness_nm = _oxide_thickness_nm(summary)
        oxide_remaining_nm = _safe_float(row.get("final_oxide_remaining_mean_nm", float("nan")))
        oxide_removed_nm = max(0.0, oxide_thickness_nm - oxide_remaining_nm) if not math.isnan(oxide_remaining_nm) else float("nan")
        silicon_recess_nm = _safe_float(row.get("final_silicon_recess_max_nm", float("nan")))
        landed = _is_valid_path(row.get("first_si_exposure_time_s", None))
        if not landed:
            si_status = "not_landed"
            oxide_to_si = float("nan")
        elif math.isnan(silicon_recess_nm) or silicon_recess_nm < divisor_floor_nm:
            si_status = "lower_bound_silicon_recess_below_floor"
            oxide_to_si = oxide_removed_nm / divisor_floor_nm if not math.isnan(oxide_removed_nm) else float("nan")
        else:
            si_status = "observed_proxy"
            oxide_to_si = oxide_removed_nm / max(divisor_floor_nm, silicon_recess_nm)

        mask_values, mask_status, mask_path = _final_mask_observables(summary, summary_path)
        siarc_loss = mask_values.get("siarc_loss_mean_nm", _safe_float(row.get("final_siarc_loss_mean_nm", float("nan"))))
        soc_loss = mask_values.get("soc_loss_mean_nm", _safe_float(row.get("final_soc_loss_mean_nm", float("nan"))))
        total_mask_loss = mask_values.get("total_mask_loss_mean_nm", _safe_float(row.get("final_total_mask_loss_mean_nm", float("nan"))))

        def selectivity_from_loss(loss_nm: float) -> float:
            if math.isnan(oxide_removed_nm) or math.isnan(loss_nm):
                return float("nan")
            return float(oxide_removed_nm / max(divisor_floor_nm, loss_nm))

        values: dict[str, Any] = {
            "run_id": row.get("run_id", ""),
            "mode": row.get("mode", ""),
            "summary_yaml": str(summary_path.resolve()) if summary_path is not None and summary_path.exists() else "",
            "mask_timeline_csv": mask_path,
            "oxide_thickness_nm": float(oxide_thickness_nm),
            "oxide_removed_mean_nm": float(oxide_removed_nm) if not math.isnan(oxide_removed_nm) else float("nan"),
            "silicon_recess_max_nm": silicon_recess_nm,
            "oxide_to_silicon_selectivity_proxy": oxide_to_si,
            "oxide_to_silicon_selectivity_status": si_status,
            "siarc_loss_mean_nm": siarc_loss,
            "soc_loss_mean_nm": soc_loss,
            "total_mask_loss_mean_nm": total_mask_loss,
            "oxide_to_siarc_selectivity_proxy": selectivity_from_loss(siarc_loss),
            "oxide_to_soc_selectivity_proxy": selectivity_from_loss(soc_loss),
            "oxide_to_total_mask_selectivity_proxy": selectivity_from_loss(total_mask_loss),
            "mask_selectivity_status": mask_status,
            "mask_metric_confidence_mean": mask_values.get(
                "mask_metric_confidence_mean",
                _safe_float(row.get("final_mask_metric_confidence_mean", float("nan"))),
            ),
            "selectivity_basis": "native geometry observables; proxy until calibrated against measured etch rates/profiles",
        }
        for column in RECIPE_COLUMNS + NATIVE_COLUMNS:
            if column in row:
                values[column] = row[column]
        rows.append(values)
    return pd.DataFrame(rows)


def fit_selectivity_models(observables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        from sklearn.linear_model import Ridge
        from sklearn.metrics import mean_absolute_error, r2_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:
        report = pd.DataFrame(
            [
                {
                    "target": "",
                    "model_type": "ridge",
                    "row_count": 0,
                    "status": "skipped_sklearn_unavailable",
                    "warning": str(exc),
                }
            ]
        )
        return report, pd.DataFrame()

    feature_columns = [column for column in RECIPE_COLUMNS + NATIVE_COLUMNS if column in observables.columns]
    targets = [
        "oxide_to_silicon_selectivity_proxy",
        "silicon_recess_max_nm",
        "oxide_to_siarc_selectivity_proxy",
        "oxide_to_soc_selectivity_proxy",
        "oxide_to_total_mask_selectivity_proxy",
    ]
    report_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    for target in targets:
        if target not in observables.columns or not feature_columns:
            continue
        fit_df = observables[feature_columns + [target]].copy()
        fit_df = fit_df.replace([np.inf, -np.inf], np.nan).dropna()
        if target.startswith("oxide_to_silicon"):
            fit_df = fit_df.loc[observables.loc[fit_df.index, "oxide_to_silicon_selectivity_status"].astype(str) == "observed_proxy"]
        if target.startswith("oxide_to_siarc") or target.startswith("oxide_to_soc") or target.startswith("oxide_to_total_mask"):
            fit_df = fit_df.loc[observables.loc[fit_df.index, "mask_selectivity_status"].astype(str) == "observed_proxy"]
        if len(fit_df) < max(5, len(feature_columns) // 2):
            report_rows.append(
                {
                    "target": target,
                    "model_type": "ridge",
                    "row_count": int(len(fit_df)),
                    "status": "too_sparse",
                    "r2": float("nan"),
                    "mae": float("nan"),
                    "warning": "Need more observed proxy rows before fitting this selectivity response.",
                }
            )
            continue

        x = fit_df[feature_columns].astype(float)
        y = fit_df[target].astype(float)
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(x, y)
        predicted = model.predict(x)
        r2 = float(r2_score(y, predicted)) if len(fit_df) >= 3 else float("nan")
        mae = float(mean_absolute_error(y, predicted))
        ridge = model.named_steps["ridge"]
        scaler = model.named_steps["standardscaler"]
        for feature, coef, mean, scale in zip(feature_columns, ridge.coef_, scaler.mean_, scaler.scale_):
            coefficient_rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "standardized_coefficient": float(coef),
                    "feature_mean": float(mean),
                    "feature_scale": float(scale),
                    "model_type": "ridge_standardized_features",
                }
            )
        report_rows.append(
            {
                "target": target,
                "model_type": "ridge_standardized_features",
                "row_count": int(len(fit_df)),
                "status": "fit_prior_diagnostic",
                "r2": r2,
                "mae": mae,
                "warning": "Diagnostic fit only; selectivity is not calibrated until compared with user etch-rate/SEM data.",
            }
        )

    return pd.DataFrame(report_rows), pd.DataFrame(coefficient_rows)


def write_selectivity_calibration_outputs(args: argparse.Namespace) -> dict[str, Path]:
    output_dir = ensure_directory(args.output_dir)
    observables = build_selectivity_observables(args.summary_csv, divisor_floor_nm=float(args.divisor_floor_nm))
    observables_csv = output_dir / "selectivity_observables.csv"
    ranked_csv = output_dir / "selectivity_ranked.csv"
    fit_report_csv = output_dir / "selectivity_fit_report.csv"
    coefficient_csv = output_dir / "selectivity_model_coefficients.csv"
    save_dataframe(observables, observables_csv)
    if observables.empty:
        save_dataframe(observables, ranked_csv)
    else:
        sort_columns = [
            column
            for column in ["oxide_to_silicon_selectivity_proxy", "oxide_removed_mean_nm", "silicon_recess_max_nm"]
            if column in observables.columns
        ]
        ranked = observables.sort_values(sort_columns, ascending=[False, False, True][: len(sort_columns)]) if sort_columns else observables
        save_dataframe(ranked, ranked_csv)
    report, coefficients = fit_selectivity_models(observables) if args.fit else (pd.DataFrame(), pd.DataFrame())
    save_dataframe(report, fit_report_csv)
    save_dataframe(coefficients, coefficient_csv)
    manifest = {
        "mode": "native_selectivity_calibration_priors",
        "summary_csv": str(Path(args.summary_csv).resolve()),
        "divisor_floor_nm": float(args.divisor_floor_nm),
        "outputs": {
            "selectivity_observables_csv": str(observables_csv.resolve()),
            "selectivity_ranked_csv": str(ranked_csv.resolve()),
            "selectivity_fit_report_csv": str(fit_report_csv.resolve()),
            "selectivity_model_coefficients_csv": str(coefficient_csv.resolve()),
        },
        "guardrails": [
            "Selectivity values are native-geometry proxy observables until calibrated against measured etch rates or SEM profiles.",
            "Mask selectivity requires pcm_mask_timeline.csv from runs created after mask-observable instrumentation was added.",
            "No fallback emulator or geometry forcing is used by this post-processor.",
        ],
    }
    write_yaml(manifest, output_dir / "selectivity_manifest.yaml")
    return {
        "observables_csv": observables_csv,
        "ranked_csv": ranked_csv,
        "fit_report_csv": fit_report_csv,
        "coefficients_csv": coefficient_csv,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build native selectivity proxy observables from a native DSD/endpoint summary.")
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--divisor-floor-nm", type=float, default=0.5)
    parser.add_argument("--no-fit", dest="fit", action="store_false", help="Skip diagnostic ridge fits.")
    parser.set_defaults(fit=True)
    return parser


def main() -> None:
    outputs = write_selectivity_calibration_outputs(build_arg_parser().parse_args())
    print("Selectivity calibration-prior outputs:")
    for key, path in outputs.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
