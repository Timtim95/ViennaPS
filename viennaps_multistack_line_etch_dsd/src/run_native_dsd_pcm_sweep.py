from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_text, write_yaml
from material_database import load_material_database
from plasma_state import plasma_state_from_native_process
from physics_confidence import confidence_records_dataframe, default_physics_confidence
from process_surrogate import normalize_recipe
from run_native_pcm_endpoint_case import run_native_pcm_endpoint_case
from surface_kinetics import estimate_surface_flux_balance


RECIPE_COLUMNS = ["N2", "CHF3_CF4_ratio", "RF_power", "pressure_mTorr", "Ar", "bias"]


def _clamp(value: float, bounds: list[float]) -> float:
    return float(max(float(bounds[0]), min(float(bounds[1]), value)))


def _recipe_from_row(row: pd.Series) -> dict[str, float]:
    return {name: float(row[name]) for name in RECIPE_COLUMNS}


def _code_from_row(row: pd.Series) -> dict[str, float]:
    coded: dict[str, float] = {}
    for name in RECIPE_COLUMNS:
        column = f"coded_{name}"
        coded[column] = float(row[column]) if column in row else float("nan")
    return coded


def map_recipe_to_native_config(
    *,
    recipe: dict[str, float],
    base_config: dict[str, Any],
    coeffs: dict[str, Any],
    mapping: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    norms = normalize_recipe(recipe, coeffs)
    gains = mapping["process_gains"]
    center = mapping["center_process"]
    bounds = mapping["process_bounds"]

    ratio_norm = float(norms["ratio_norm"])
    n2_norm = float(norms["N2_norm"])
    rf_norm = float(norms["RF_norm"])
    pressure_norm = float(norms["pressure_norm"])
    ar_norm = float(norms["Ar_norm"])
    bias_norm = float(norms["bias_norm"])

    ion_flux = float(center["ionFlux"]) * (
        1.0
        + float(gains["ionFlux"]["RF_norm"]) * rf_norm
        + float(gains["ionFlux"]["pressure_norm"]) * pressure_norm
    )
    etchant_flux = float(center["etchantFlux"]) * (
        1.0
        + float(gains["etchantFlux"]["negative_ratio_norm"]) * max(0.0, -ratio_norm)
        + float(gains["etchantFlux"]["RF_norm"]) * rf_norm
        + float(gains["etchantFlux"]["positive_N2_norm"]) * max(0.0, n2_norm)
    )
    passivation_flux = float(center["passivationFlux"]) * (
        1.0
        + float(gains["passivationFlux"]["ratio_norm"]) * ratio_norm
        + float(gains["passivationFlux"]["N2_norm"]) * n2_norm
        + float(gains["passivationFlux"]["pressure_norm"]) * pressure_norm
    )
    mean_energy = (
        float(center["meanEnergy_eV"])
        + float(gains["meanEnergy_eV"]["bias_norm_eV"]) * bias_norm
        + float(gains["meanEnergy_eV"]["RF_norm_eV"]) * rf_norm
        + float(gains["meanEnergy_eV"]["pressure_norm_eV"]) * pressure_norm
        + float(gains["meanEnergy_eV"]["Ar_norm_eV"]) * ar_norm
    )
    sigma_energy = (
        float(center["sigmaEnergy_eV"])
        + float(gains["sigmaEnergy_eV"]["pressure_norm_eV"]) * pressure_norm
        + float(gains["sigmaEnergy_eV"]["abs_bias_norm_eV"]) * abs(bias_norm)
        + float(gains["sigmaEnergy_eV"]["abs_RF_norm_eV"]) * abs(rf_norm)
    )
    ion_exponent = (
        float(center["ionExponent"])
        + float(gains["ionExponent"]["pressure_norm"]) * pressure_norm
        + float(gains["ionExponent"]["positive_ratio_norm"]) * max(0.0, ratio_norm)
        + float(gains["ionExponent"]["bias_norm"]) * bias_norm
    )

    process_override = {
        "ionFlux": _clamp(ion_flux, bounds["ionFlux"]),
        "etchantFlux": _clamp(etchant_flux, bounds["etchantFlux"]),
        "passivationFlux": _clamp(passivation_flux, bounds["passivationFlux"]),
        "meanEnergy_eV": _clamp(mean_energy, bounds["meanEnergy_eV"]),
        "sigmaEnergy_eV": _clamp(sigma_energy, bounds["sigmaEnergy_eV"]),
        "ionExponent": _clamp(ion_exponent, bounds["ionExponent"]),
    }

    material_priors = mapping.get("material_selectivity_priors", {})
    materials_override: dict[str, Any] = {}
    for material in ("SIARC", "SOC"):
        if material not in base_config.get("materials", {}):
            continue
        base_material = dict(base_config["materials"][material])
        prior = material_priors.get(material, {})
        if "beta_e" in base_material:
            beta_e = float(base_material["beta_e"]) * (
                1.0
                + float(prior.get("beta_e_negative_ratio_gain", 0.0)) * max(0.0, -ratio_norm)
                - float(prior.get("beta_e_positive_ratio_loss", 0.0)) * max(0.0, ratio_norm)
            )
            base_material["beta_e"] = max(0.01, beta_e)
        if "beta_p" in base_material:
            beta_p = float(base_material["beta_p"]) * (
                1.0 + float(prior.get("beta_p_Ar_gain", 0.0)) * max(0.0, ar_norm)
            )
            base_material["beta_p"] = max(0.001, beta_p)
        if "Eth_sp" in base_material:
            eth_sp = float(base_material["Eth_sp"]) - float(prior.get("Eth_sp_bias_drop_eV", 0.0)) * max(0.0, bias_norm)
            base_material["Eth_sp"] = max(5.0, eth_sp)
        materials_override[material] = base_material

    if "Polymer" in base_config.get("materials", {}):
        base_polymer = dict(base_config["materials"]["Polymer"])
        prior = material_priors.get("Polymer", {})
        if "A_ie" in base_polymer:
            a_ie = float(base_polymer["A_ie"]) * (
                1.0
                + float(prior.get("A_ie_bias_gain", 0.0)) * max(0.0, bias_norm)
                - float(prior.get("A_ie_pressure_loss", 0.0)) * max(0.0, pressure_norm)
            )
            base_polymer["A_ie"] = max(0.001, a_ie)
        materials_override["Polymer"] = base_polymer

    native_config = deep_merge_dicts(
        base_config,
        {
            "process": process_override,
            "materials": materials_override,
            "native_dsd_recipe": recipe,
            "native_dsd_mapping": {
                "normalization": norms,
                "mapping_source": "config/native_dsd_mapping.yaml",
                "scope": "calibration-prior recipe-to-effective-ViennaPS mapping",
            },
        },
    )
    mapping_summary = {
        "recipe": recipe,
        "normalized": norms,
        "process": process_override,
        "materials_override": materials_override,
        "notes": [
            "Recipe factors are mapped to effective ViennaPS FluorocarbonEtching inputs.",
            "This is a surrogate prior mapping, not reactor-scale plasma prediction.",
            "Center recipe is anchored to the low-energy native PCM endpoint condition that etched oxide at about 9.8 A/s.",
        ],
    }
    return native_config, mapping_summary


def _flatten_summary(run_id: str, recipe: dict[str, float], coded: dict[str, float], mapping_summary: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    process = mapping_summary["process"]
    transport = summary.get("transport_scores", {}) or {}
    return {
        "run_id": run_id,
        **recipe,
        **coded,
        "mode": summary.get("mode", ""),
        "process_apply_called": bool(summary.get("process_apply_called", False)),
        "calculate_flux_called": bool(summary.get("calculate_flux_called", False)),
        "first_si_exposure_time_s": summary.get("first_si_exposure_time_s"),
        "final_process_time_s": summary.get("final_process_time_s"),
        "oxide_etch_rate_A_per_s_mean_window": summary.get("oxide_etch_rate_A_per_s_mean_window"),
        "final_oxide_clear_pct_mean_window": summary.get("final_oxide_clear_pct_mean_window"),
        "final_oxide_clear_pct_max_window": summary.get("final_oxide_clear_pct_max_window"),
        "final_oxide_remaining_mean_nm": summary.get("final_oxide_remaining_mean_nm"),
        "final_silicon_recess_max_nm": summary.get("final_silicon_recess_max_nm"),
        "final_siarc_remaining_mean_nm": summary.get("final_siarc_remaining_mean_nm"),
        "final_soc_remaining_mean_nm": summary.get("final_soc_remaining_mean_nm"),
        "final_siarc_loss_mean_nm": summary.get("final_siarc_loss_mean_nm"),
        "final_soc_loss_mean_nm": summary.get("final_soc_loss_mean_nm"),
        "final_total_mask_loss_mean_nm": summary.get("final_total_mask_loss_mean_nm"),
        "final_mask_metric_confidence_mean": summary.get("final_mask_metric_confidence_mean"),
        "metric_confidence_score": transport.get("metric_confidence_score"),
        "region_confidence_score": transport.get("region_confidence_score"),
        "signal_score": transport.get("signal_score"),
        "geometry_loading_divergence_score": transport.get("geometry_loading_divergence_score"),
        "ionFlux": process["ionFlux"],
        "etchantFlux": process["etchantFlux"],
        "passivationFlux": process["passivationFlux"],
        "meanEnergy_eV": process["meanEnergy_eV"],
        "sigmaEnergy_eV": process["sigmaEnergy_eV"],
        "ionExponent": process["ionExponent"],
        "summary_yaml": summary.get("summary_yaml", ""),
    }


def _write_run_physics_priors(
    *,
    run_dir: Path,
    recipe: dict[str, float],
    mapping_summary: dict[str, Any],
    material_db: dict[str, Any],
    materials: list[str],
) -> dict[str, str]:
    physics_dir = ensure_directory(run_dir / "physics_priors")
    plasma_state = plasma_state_from_native_process(
        mapping_summary["process"],
        source="native_dsd_recipe_mapping_prior",
        recipe=recipe,
    )
    plasma_state_path = physics_dir / "plasma_state_prior.yaml"
    write_yaml(plasma_state, plasma_state_path)
    confidence_records = {
        "recipe_to_native_mapping": default_physics_confidence(
            "prior",
            notes=[
                "DSD recipe factors are mapped to effective native ViennaPS inputs as calibration priors.",
            ],
        ),
        "material_selectivity_priors": default_physics_confidence(
            "prior",
            notes=[
                "Si, SOC, and SiARC selectivity values are not measured yet and should be calibrated from endpoint/SEM data.",
            ],
            overrides={"extrapolation_risk": "high"},
        ),
        "surface_kinetics_balance": default_physics_confidence(
            "prior",
            notes=[
                "Reduced surface-balance outputs are explanatory priors and do not force geometry.",
            ],
        ),
    }
    confidence_path = physics_dir / "physics_confidence.csv"
    save_dataframe(confidence_records_dataframe(confidence_records), confidence_path)

    balance_rows: list[dict[str, Any]] = []
    for material in materials:
        balance = estimate_surface_flux_balance(plasma_state, material, material_db)
        balance_rows.append(
            {
                "material": material,
                **{f"input_{key}": value for key, value in balance["inputs"].items()},
                **{f"component_{key}": value for key, value in balance["components"].items()},
                **{f"index_{key}": value for key, value in balance["indices"].items()},
            }
        )
    balance_path = physics_dir / "surface_balance_priors.csv"
    save_dataframe(pd.DataFrame(balance_rows), balance_path)
    return {
        "plasma_state_prior_yaml": str(plasma_state_path.resolve()),
        "surface_balance_priors_csv": str(balance_path.resolve()),
        "physics_confidence_csv": str(confidence_path.resolve()),
    }


def run_native_dsd_pcm_sweep(args: argparse.Namespace) -> dict[str, Path]:
    design = pd.read_csv(args.design)
    if args.max_runs is not None:
        design = design.head(int(args.max_runs))
    base_config = load_yaml(args.base_config)
    coeffs = load_yaml(args.coeffs)
    mapping = load_yaml(args.mapping)
    output_root = ensure_directory(args.output_root)
    results_dir = ensure_directory(args.results)
    material_db = load_material_database(args.material_database) if args.write_physics_priors else None
    physics_prior_rows: list[dict[str, Any]] = []

    summary_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    for _, row in design.iterrows():
        run_id_raw = int(row["run_id"])
        if run_id_raw < int(args.start_run):
            continue
        run_id = f"run_{run_id_raw:03d}"
        run_dir = ensure_directory(output_root / run_id)
        recipe = _recipe_from_row(row)
        coded = _code_from_row(row)
        native_config, mapping_summary = map_recipe_to_native_config(
            recipe=recipe,
            base_config=base_config,
            coeffs=coeffs,
            mapping=mapping,
        )
        config_path = run_dir / "native_pcm_config.yaml"
        write_yaml(native_config, config_path)
        write_yaml(mapping_summary, run_dir / "recipe_to_native_mapping.yaml")
        write_yaml({"run_id": run_id_raw, **recipe, **coded}, run_dir / "recipe.yaml")
        if args.write_physics_priors and material_db is not None:
            prior_paths = _write_run_physics_priors(
                run_dir=run_dir,
                recipe=recipe,
                mapping_summary=mapping_summary,
                material_db=material_db,
                materials=list(args.physics_prior_materials),
            )
            physics_prior_rows.append({"run_id": run_id, **prior_paths})
            save_dataframe(pd.DataFrame(physics_prior_rows), results_dir / "native_dsd_physics_priors.csv")

        summary_path = run_dir / "pcm_endpoint_summary.yaml"
        if args.resume and summary_path.exists():
            try:
                summary = load_yaml(summary_path)
                summary["summary_yaml"] = str(summary_path.resolve())
                summary_rows.append(_flatten_summary(run_id, recipe, coded, mapping_summary, summary))
                continue
            except Exception:
                pass

        try:
            summary = run_native_pcm_endpoint_case(
                config_path=config_path,
                output_dir=run_dir,
                case_id=None,
                layout_id=args.layout_id,
                chunk_time_s=float(args.chunk_time_s),
                max_time_s=float(args.max_time_s),
                overetch_fraction=float(args.overetch_fraction),
                rays_per_point=int(args.rays_per_point) if args.rays_per_point is not None else None,
                max_reflections=int(args.max_reflections) if args.max_reflections is not None else None,
                num_threads=int(args.num_threads) if args.num_threads is not None else None,
                flux_engine=args.flux_engine,
                x_samples_per_window=int(args.x_samples_per_window),
                mask_samples_per_feature=int(args.mask_samples_per_feature),
                oxide_clear_threshold_nm=float(args.oxide_clear_threshold_nm),
                flux_every_step=False,
                final_flux=bool(args.final_flux),
                save_hull=not bool(args.no_hull_export),
                save_volume=not bool(args.no_volume_export),
                silicon_buffer_nm=args.silicon_buffer_nm,
            )
            summary["summary_yaml"] = str(summary_path.resolve())
            summary_rows.append(_flatten_summary(run_id, recipe, coded, mapping_summary, summary))
            save_dataframe(pd.DataFrame(summary_rows), results_dir / "native_dsd_summary_partial.csv")
        except Exception as exc:
            failure = {
                "run_id": run_id,
                **recipe,
                "error": str(exc),
                "run_dir": str(run_dir.resolve()),
            }
            failure_rows.append(failure)
            save_dataframe(pd.DataFrame(failure_rows), results_dir / "native_dsd_failures.csv")
            if args.stop_on_failure:
                break

    summary_csv = results_dir / "native_dsd_summary.csv"
    failures_csv = results_dir / "native_dsd_failures.csv"
    ranked_csv = results_dir / "native_dsd_ranked.csv"
    summary_df = pd.DataFrame(summary_rows)
    save_dataframe(summary_df, summary_csv)
    if failure_rows:
        save_dataframe(pd.DataFrame(failure_rows), failures_csv)
    else:
        save_dataframe(pd.DataFrame(columns=["run_id", "error", "run_dir"]), failures_csv)

    if not summary_df.empty:
        ranked = summary_df.sort_values(
            ["final_oxide_clear_pct_max_window", "final_silicon_recess_max_nm", "oxide_etch_rate_A_per_s_mean_window"],
            ascending=[False, True, False],
        )
        save_dataframe(ranked, ranked_csv)
    else:
        save_dataframe(summary_df, ranked_csv)

    write_text(
        "\n".join(
            [
                "mode: native_viennaps_pcm_dsd_sweep",
                f"design: {Path(args.design).resolve()}",
                f"runs_completed: {len(summary_rows)}",
                f"runs_failed: {len(failure_rows)}",
                f"summary_csv: {summary_csv.resolve()}",
                f"ranked_csv: {ranked_csv.resolve()}",
                "mapping: calibration-prior recipe factors to effective ViennaPS FluorocarbonEtching inputs",
            ]
        )
        + "\n",
        results_dir / "native_dsd_sweep_log.txt",
    )
    return {"summary_csv": summary_csv, "ranked_csv": ranked_csv, "failures_csv": failures_csv}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a native ViennaPS PCM endpoint sweep from the 17-run DSD design.")
    parser.add_argument("--design", type=Path, default=ROOT / "designs" / "dsd_17_runs.csv")
    parser.add_argument("--base-config", type=Path, default=ROOT / "config" / "native_pcm_transport.yaml")
    parser.add_argument("--coeffs", type=Path, default=ROOT / "config" / "model_coefficients.yaml")
    parser.add_argument("--mapping", type=Path, default=ROOT / "config" / "native_dsd_mapping.yaml")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "native_dsd_pcm")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "native_dsd_pcm")
    parser.add_argument("--layout-id", type=str, default="representative_mix")
    parser.add_argument("--chunk-time-s", type=float, default=12.0)
    parser.add_argument("--max-time-s", type=float, default=170.0)
    parser.add_argument("--overetch-fraction", type=float, default=0.15)
    parser.add_argument("--rays-per-point", type=int, default=40)
    parser.add_argument("--max-reflections", type=int, default=1)
    parser.add_argument("--num-threads", type=int, default=None, help="ViennaPS thread count. Defaults to auto/all visible CPUs.")
    parser.add_argument("--flux-engine", type=str, default=None, help="ViennaPS flux engine, e.g. AUTO, CPU_TRIANGLE, or AUTO_GPU_IF_AVAILABLE.")
    parser.add_argument("--x-samples-per-window", type=int, default=21)
    parser.add_argument("--mask-samples-per-feature", type=int, default=9)
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0)
    parser.add_argument("--no-hull-export", action="store_true", help="Skip hull VTP/PVD export during fast screening.")
    parser.add_argument("--no-volume-export", action="store_true", help="Skip volume VTU/PVD export during fast screening.")
    parser.add_argument("--silicon-buffer-nm", type=float, default=None, help="Override silicon/a-Si base visual buffer height; 100 A = 10 nm.")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--start-run", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--final-flux", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--write-physics-priors", action="store_true", help="Write per-run plasma-state and surface-balance prior files.")
    parser.add_argument("--material-database", type=Path, default=ROOT / "config" / "material_database.yaml")
    parser.add_argument(
        "--physics-prior-materials",
        nargs="+",
        default=["SiO2", "Si", "SOC", "SiARC", "Polymer"],
        help="Materials to include in per-run reduced surface-balance prior CSVs.",
    )
    return parser


def main() -> None:
    outputs = run_native_dsd_pcm_sweep(build_arg_parser().parse_args())
    print(f"Native DSD PCM sweep summary: {outputs['summary_csv']}")
    print(f"Native DSD PCM ranked results: {outputs['ranked_csv']}")
    print(f"Native DSD PCM failures: {outputs['failures_csv']}")


if __name__ == "__main__":
    main()
