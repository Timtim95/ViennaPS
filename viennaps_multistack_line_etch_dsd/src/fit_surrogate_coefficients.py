from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from calibration_dataset import CalibrationDataset
from data_ingestion import load_etch_data, load_profile_data, load_registry
from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_text, write_yaml


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TARGETS = [
    "oxide_etch_rate_nm_min",
    "silicon_etch_rate_nm_min",
    "mask_etch_rate_nm_min",
    "selectivity",
    "sidewall_angle_deg",
    "silicon_recess_nm",
    "microtrench_depth_nm",
]

SENSITIVITY_FEATURES = ["RF_norm", "pressure_norm", "Ar_norm", "bias_norm", "N2_norm", "ratio_norm"]


def build_candidate_models() -> dict[str, Pipeline]:
    return {
        "linear_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        ),
        "ridge_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "polynomial2_ridge": Pipeline(
            [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
    }


def extract_model_coefficients(model: Pipeline, feature_columns: list[str]) -> tuple[list[str], list[float], float]:
    if "poly" in model.named_steps:
        poly = model.named_steps["poly"]
        feature_names = poly.get_feature_names_out(feature_columns).tolist()
    else:
        feature_names = feature_columns

    estimator = model.named_steps["model"]
    coefficients = estimator.coef_.ravel().tolist() if hasattr(estimator.coef_, "ravel") else list(estimator.coef_)
    intercept = float(estimator.intercept_) if np.isscalar(estimator.intercept_) else float(np.asarray(estimator.intercept_).ravel()[0])
    return feature_names, coefficients, intercept


def evaluate_target_models(calibration_dataset: CalibrationDataset, target_column: str) -> dict[str, Any]:
    prepared = calibration_dataset.prepare_X_y_arrays(target_column)
    n_rows = len(prepared.y)
    if n_rows < 3:
        return {
            "target": target_column,
            "status": "skipped",
            "warning": "too sparse for fitting",
            "n_rows": n_rows,
            "n_public_rows": int((prepared.dataframe.get("data_tag", pd.Series(dtype=str)) == "public_prior").sum()) if not prepared.dataframe.empty else 0,
            "n_user_rows": int((prepared.dataframe.get("data_tag", pd.Series(dtype=str)).str.startswith("user_")).sum()) if not prepared.dataframe.empty else 0,
        }

    candidates = []
    for model_name, model in build_candidate_models().items():
        fitted = model.fit(prepared.X, prepared.y, model__sample_weight=prepared.sample_weight if "model__sample_weight" in model.get_params() else prepared.sample_weight)
        predictions = fitted.predict(prepared.X)
        mae = float(mean_absolute_error(prepared.y, predictions, sample_weight=prepared.sample_weight))
        r2 = float(r2_score(prepared.y, predictions, sample_weight=prepared.sample_weight)) if n_rows >= 3 else float("nan")
        feature_names, coefficients, intercept = extract_model_coefficients(fitted, prepared.feature_columns)
        candidates.append(
            {
                "model_name": model_name,
                "pipeline": fitted,
                "predictions": predictions,
                "mae": mae,
                "r2": r2,
                "feature_names": feature_names,
                "coefficients": coefficients,
                "intercept": intercept,
            }
        )

    candidates.sort(key=lambda item: item["mae"])
    best = candidates[0]
    linear_candidate = next((candidate for candidate in candidates if candidate["model_name"] == "linear_regression"), None)
    if linear_candidate is not None and linear_candidate["mae"] <= best["mae"] * 1.05:
        best = linear_candidate

    warning = ""
    if n_rows < 5:
        warning = "Fit is based on fewer than 5 rows; treat coefficients as provisional priors."

    return {
        "target": target_column,
        "status": "fit",
        "warning": warning,
        "n_rows": n_rows,
        "n_public_rows": int((prepared.dataframe["data_tag"] == "public_prior").sum()),
        "n_user_rows": int((prepared.dataframe["data_tag"].str.startswith("user_")).sum()),
        "model_name": best["model_name"],
        "mae": best["mae"],
        "r2": best["r2"],
        "predictions": best["predictions"],
        "truth": prepared.y,
        "feature_names": best["feature_names"],
        "coefficients": best["coefficients"],
        "intercept": best["intercept"],
        "fit_dataframe": prepared.dataframe,
    }


def fit_linear_sensitivities(calibration_dataset: CalibrationDataset, target_column: str) -> dict[str, float]:
    prepared = calibration_dataset.prepare_X_y_arrays(target_column, feature_columns=SENSITIVITY_FEATURES)
    if len(prepared.y) < 3:
        return {}
    model = LinearRegression()
    model.fit(prepared.X, prepared.y, sample_weight=prepared.sample_weight)
    intercept = float(model.intercept_)
    denominator = max(abs(intercept), 1.0)
    return {feature: float(coef) / denominator for feature, coef in zip(prepared.feature_columns, model.coef_)}


def _clamp(value: float, lower: float, upper: float) -> float:
    return float(max(lower, min(upper, value)))


def derive_surrogate_overrides(best_fit_results: list[dict[str, Any]], calibration_dataset: CalibrationDataset, base_coeffs: dict[str, Any]) -> dict[str, Any]:
    oxide_sensitivity = fit_linear_sensitivities(calibration_dataset, "oxide_etch_rate_nm_min")
    silicon_sensitivity = fit_linear_sensitivities(calibration_dataset, "silicon_etch_rate_nm_min")
    angle_sensitivity = fit_linear_sensitivities(calibration_dataset, "sidewall_angle_deg")
    microtrench_sensitivity = fit_linear_sensitivities(calibration_dataset, "microtrench_depth_nm")

    overrides: dict[str, Any] = {}
    if oxide_sensitivity:
        overrides = deep_merge_dicts(
            overrides,
            {
                "flux": {
                    "rf_flux_gain_per_norm": _clamp(
                        base_coeffs["flux"]["rf_flux_gain_per_norm"] * (1.0 + oxide_sensitivity.get("RF_norm", 0.0)),
                        0.0,
                        2.0,
                    ),
                    "pressure_flux_loss_per_norm": _clamp(
                        base_coeffs["flux"]["pressure_flux_loss_per_norm"] * (1.0 - oxide_sensitivity.get("pressure_norm", 0.0)),
                        0.0,
                        1.0,
                    ),
                },
                "chemistry": {
                    "n2_etch_inhibition_per_norm": _clamp(
                        base_coeffs["chemistry"]["n2_etch_inhibition_per_norm"] * (1.0 - oxide_sensitivity.get("N2_norm", 0.0)),
                        0.0,
                        1.5,
                    ),
                    "chf3_passivation_gain_per_ratio_norm": _clamp(
                        base_coeffs["chemistry"]["chf3_passivation_gain_per_ratio_norm"] * (1.0 - oxide_sensitivity.get("ratio_norm", 0.0)),
                        0.0,
                        2.5,
                    ),
                    "cf4_rich_oxide_gain_per_negative_ratio_norm": _clamp(
                        base_coeffs["chemistry"]["cf4_rich_oxide_gain_per_negative_ratio_norm"] * (1.0 - oxide_sensitivity.get("ratio_norm", 0.0)),
                        0.0,
                        2.5,
                    ),
                },
                "sputter": {
                    "ar_sputter_gain_per_norm": _clamp(
                        base_coeffs["sputter"]["ar_sputter_gain_per_norm"] * (1.0 + oxide_sensitivity.get("Ar_norm", 0.0)),
                        0.0,
                        2.5,
                    ),
                    "bias_sputter_gain_per_norm": _clamp(
                        base_coeffs["sputter"]["bias_sputter_gain_per_norm"] * (1.0 + oxide_sensitivity.get("bias_norm", 0.0)),
                        0.0,
                        2.5,
                    ),
                },
            },
        )

    if angle_sensitivity:
        overrides = deep_merge_dicts(
            overrides,
            {
                "profile": {
                    "sidewall_passivation_strength": _clamp(
                        base_coeffs["profile"]["sidewall_passivation_strength"] * (1.0 + angle_sensitivity.get("ratio_norm", 0.0)),
                        0.05,
                        2.5,
                    ),
                },
                "iadf": {
                    "pressure_sigma_deg_per_norm": _clamp(
                        base_coeffs["iadf"]["pressure_sigma_deg_per_norm"] * (1.0 - angle_sensitivity.get("pressure_norm", 0.0)),
                        0.1,
                        12.0,
                    ),
                },
            },
        )

    if silicon_sensitivity or microtrench_sensitivity:
        ar_effect = silicon_sensitivity.get("Ar_norm", 0.0) + microtrench_sensitivity.get("Ar_norm", 0.0)
        bias_effect = silicon_sensitivity.get("bias_norm", 0.0) + microtrench_sensitivity.get("bias_norm", 0.0)
        overrides = deep_merge_dicts(
            overrides,
            {
                "profile": {
                    "microtrench_ar_gain": _clamp(
                        base_coeffs["profile"]["microtrench_ar_gain"] * (1.0 + ar_effect),
                        0.0,
                        3.0,
                    ),
                    "microtrench_bias_gain": _clamp(
                        base_coeffs["profile"]["microtrench_bias_gain"] * (1.0 + bias_effect),
                        0.0,
                        3.0,
                    ),
                    "microtrench_ar_sputter_gain": _clamp(
                        base_coeffs["profile"]["microtrench_ar_sputter_gain"] * (1.0 + 0.5 * (ar_effect + bias_effect)),
                        0.0,
                        3.0,
                    ),
                }
            },
        )

    _ = best_fit_results
    return overrides


def create_parity_plot(output_path: Path, truth: np.ndarray | None, predictions: np.ndarray | None, title: str, x_label: str, y_label: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    if truth is None or predictions is None or len(truth) == 0:
        ax.text(0.5, 0.5, "No fitted data available", ha="center", va="center")
        ax.set_axis_off()
    else:
        ax.scatter(truth, predictions)
        min_value = float(min(np.min(truth), np.min(predictions)))
        max_value = float(max(np.max(truth), np.max(predictions)))
        ax.plot([min_value, max_value], [min_value, max_value], linestyle="--")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.3)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def create_residual_plot(output_path: Path, truth: np.ndarray | None, predictions: np.ndarray | None, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    if truth is None or predictions is None or len(truth) == 0:
        ax.text(0.5, 0.5, "No fitted data available", ha="center", va="center")
        ax.set_axis_off()
    else:
        residuals = truth - predictions
        ax.scatter(predictions, residuals)
        ax.axhline(0.0, linestyle="--")
        ax.set_xlabel("predicted")
        ax.set_ylabel("residual")
        ax.grid(True, alpha=0.3)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_fit_report_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result in results:
        rows.append(
            {
                "target_fitted": result["target"],
                "model_type": result.get("model_name", ""),
                "status": result["status"],
                "number_of_public_rows": result.get("n_public_rows", 0),
                "number_of_user_rows": result.get("n_user_rows", 0),
                "number_of_rows_used": result.get("n_rows", 0),
                "R2": result.get("r2", np.nan),
                "MAE": result.get("mae", np.nan),
                "warning": result.get("warning", ""),
            }
        )
    return rows


def run_fitting(
    etch_data_paths: list[Path],
    user_etch_data_paths: list[Path],
    user_profile_paths: list[Path],
    registry_path: Path | None,
    base_config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    ensure_directory(output_dir)
    base_coeffs = load_yaml(base_config_path)
    registry_df = load_registry(registry_path) if registry_path and registry_path.exists() else None
    calibration_dataset = CalibrationDataset(base_coeffs, registry_df=registry_df)

    for path in etch_data_paths:
        calibration_dataset.add_public_prior(load_etch_data(path))
    for path in user_etch_data_paths:
        calibration_dataset.add_user_etch_rate(load_etch_data(path))
    for path in user_profile_paths:
        calibration_dataset.add_user_profile(load_profile_data(path))

    results = [evaluate_target_models(calibration_dataset, target) for target in DEFAULT_TARGETS]
    fit_report_rows = build_fit_report_rows(results)
    fit_report_df = pd.DataFrame(fit_report_rows)
    save_dataframe(fit_report_df, output_dir / "fit_report.csv")

    best_oxide = next((result for result in results if result["target"] == "oxide_etch_rate_nm_min" and result["status"] == "fit"), None)
    best_selectivity = next((result for result in results if result["target"] == "selectivity" and result["status"] == "fit"), None)
    first_fit = next((result for result in results if result["status"] == "fit"), None)

    create_parity_plot(
        output_dir / "parity_oxide_rate.png",
        None if best_oxide is None else best_oxide["truth"],
        None if best_oxide is None else best_oxide["predictions"],
        "Parity Plot: Oxide Etch Rate",
        "measured oxide rate",
        "predicted oxide rate",
    )
    create_parity_plot(
        output_dir / "parity_selectivity.png",
        None if best_selectivity is None else best_selectivity["truth"],
        None if best_selectivity is None else best_selectivity["predictions"],
        "Parity Plot: Selectivity",
        "measured selectivity",
        "predicted selectivity",
    )
    create_residual_plot(
        output_dir / "residuals.png",
        None if first_fit is None else first_fit["truth"],
        None if first_fit is None else first_fit["predictions"],
        "Residuals",
    )

    surrogate_overrides = derive_surrogate_overrides(results, calibration_dataset, base_coeffs)
    merged_coefficients = deep_merge_dicts(base_coeffs, surrogate_overrides)
    coefficient_models = {
        result["target"]: {
            "model_type": result.get("model_name", ""),
            "status": result["status"],
            "intercept": result.get("intercept", None),
            "coefficients": dict(zip(result.get("feature_names", []), result.get("coefficients", []))),
            "R2": result.get("r2", None),
            "MAE": result.get("mae", None),
            "warning": result.get("warning", ""),
        }
        for result in results
    }

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "base_config_source": str(base_config_path),
        "base_coefficients_snapshot": base_coeffs,
        "surrogate_overrides": surrogate_overrides,
        "merged_coefficients": merged_coefficients,
        "selected_models": coefficient_models,
    }
    write_yaml(payload, output_dir / "fitted_coefficients.yaml")

    public_rows = int((calibration_dataset.prepare_feature_target_frame().get("data_tag", pd.Series(dtype=str)) == "public_prior").sum())
    user_rows = int((calibration_dataset.prepare_feature_target_frame().get("data_tag", pd.Series(dtype=str)).astype(str).str.startswith("user_")).sum())
    notes_lines = [
        "Calibration notes",
        "",
        "Public and literature rows are treated as priors.",
        "User-provided real process data should dominate later calibration passes.",
        "The coefficient override mapping is heuristic and intentionally transparent.",
        f"Public rows loaded: {public_rows}",
        f"User rows loaded: {user_rows}",
    ]
    sparse_targets = [row["target_fitted"] for row in fit_report_rows if str(row["status"]) != "fit"]
    if sparse_targets:
        notes_lines.append(f"Sparse or skipped targets: {', '.join(sparse_targets)}")
    write_text("\n".join(notes_lines), output_dir / "model_notes.txt")

    return {
        "fit_report": output_dir / "fit_report.csv",
        "fitted_coefficients": output_dir / "fitted_coefficients.yaml",
        "notes": output_dir / "model_notes.txt",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit interpretable surrogate calibration models and emit heuristic coefficient overrides.")
    parser.add_argument("--etch-data", type=str, nargs="*", default=[str(ROOT / "data_sources" / "extracted_etch_data_template.csv")])
    parser.add_argument("--user-etch-data", type=str, nargs="*", default=[])
    parser.add_argument("--user-profile-data", type=str, nargs="*", default=[])
    parser.add_argument("--registry", type=str, default=str(ROOT / "data_sources" / "public_data_registry.csv"))
    parser.add_argument("--base-config", type=str, default=str(ROOT / "config" / "model_coefficients.yaml"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "results" / "calibration"))
    args = parser.parse_args()

    outputs = run_fitting(
        etch_data_paths=[Path(path) for path in args.etch_data],
        user_etch_data_paths=[Path(path) for path in args.user_etch_data],
        user_profile_paths=[Path(path) for path in args.user_profile_data],
        registry_path=Path(args.registry) if args.registry else None,
        base_config_path=Path(args.base_config),
        output_dir=Path(args.output_dir),
    )
    print(f"Fit report written to {outputs['fit_report']}")
    print(f"Fitted coefficients written to {outputs['fitted_coefficients']}")


if __name__ == "__main__":
    main()
