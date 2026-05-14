from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from calibration_observables import write_calibration_observable_outputs
from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_text, write_yaml
from run_native_pcm_endpoint_case import run_native_pcm_endpoint_case
from transport_observables import write_transport_outputs_from_run_dir


def microtrench_case_definitions() -> list[dict[str, Any]]:
    """Native-regime probes; no geometry forcing or artificial microtrench term."""

    return [
        {
            "case_id": "control_passivated_pressure_proxy",
            "regime": "control",
            "description": "Higher passivation and broader angular spread; should suppress gouge/microtrench tendency.",
            "overrides": {
                "process": {
                    "ionFlux": 16.0,
                    "etchantFlux": 42.0,
                    "passivationFlux": 5.6,
                    "meanEnergy_eV": 55.0,
                    "sigmaEnergy_eV": 14.0,
                    "ionExponent": 70.0,
                },
                "solver": {"max_reflections": 1},
            },
        },
        {
            "case_id": "sputter_low_pressure_proxy",
            "regime": "high_sputter_low_pressure",
            "description": "High ion flux/energy, narrow angular distribution, low passivation; target native bottom-corner sputter sensitivity.",
            "overrides": {
                "process": {
                    "ionFlux": 32.0,
                    "etchantFlux": 70.0,
                    "passivationFlux": 0.9,
                    "meanEnergy_eV": 105.0,
                    "sigmaEnergy_eV": 5.0,
                    "ionExponent": 150.0,
                },
                "materials": {
                    "OXIDE": {"beta_p": 0.10, "Eth_sp": 18.0},
                    "SILICON": {"beta_p": 0.16, "Eth_sp": 18.0},
                    "SOC": {"beta_p": 0.25, "Eth_sp": 18.0},
                    "SIARC": {"beta_p": 0.18, "Eth_sp": 16.0},
                },
                "solver": {"max_reflections": 1},
            },
        },
        {
            "case_id": "reflection_enhanced_sputter",
            "regime": "reflection_enhanced_high_sputter",
            "description": "Same sputter-rich state with more native ray reflections to test emergent bottom-edge enhancement.",
            "overrides": {
                "process": {
                    "ionFlux": 32.0,
                    "etchantFlux": 70.0,
                    "passivationFlux": 0.9,
                    "meanEnergy_eV": 105.0,
                    "sigmaEnergy_eV": 5.0,
                    "ionExponent": 150.0,
                },
                "materials": {
                    "OXIDE": {"beta_p": 0.10, "Eth_sp": 18.0},
                    "SILICON": {"beta_p": 0.16, "Eth_sp": 18.0},
                    "SOC": {"beta_p": 0.25, "Eth_sp": 18.0},
                    "SIARC": {"beta_p": 0.18, "Eth_sp": 16.0},
                },
                "solver": {"max_reflections": 3},
            },
        },
        {
            "case_id": "high_energy_passivated_counterexample",
            "regime": "high_energy_high_passivation",
            "description": "High energy but strong passivation; useful counterexample if microtrench is passivation-suppressed.",
            "overrides": {
                "process": {
                    "ionFlux": 28.0,
                    "etchantFlux": 54.0,
                    "passivationFlux": 6.5,
                    "meanEnergy_eV": 95.0,
                    "sigmaEnergy_eV": 8.0,
                    "ionExponent": 130.0,
                },
                "materials": {
                    "OXIDE": {"beta_p": 0.06, "Eth_sp": 22.0},
                    "SILICON": {"beta_p": 0.08, "Eth_sp": 24.0},
                },
                "solver": {"max_reflections": 2},
            },
        },
    ]


def amplified_microtrench_case_definitions() -> list[dict[str, Any]]:
    """Higher-risk native probes intended to make sidewall-adjacent gouge visible.

    These cases still only alter native FluorocarbonEtching inputs, material sputter
    priors, and ray-tracing settings. They do not impose a microtrench geometry.
    """

    return [
        {
            "case_id": "vertical_sputter_no_reflection_control",
            "regime": "high_sputter_vertical_control",
            "description": "High sputter/low passivation with very directional ions and no reflections; control for reflection-driven sidewall gouge.",
            "overrides": {
                "process": {
                    "ionFlux": 44.0,
                    "etchantFlux": 64.0,
                    "passivationFlux": 0.35,
                    "meanEnergy_eV": 140.0,
                    "sigmaEnergy_eV": 4.0,
                    "ionExponent": 260.0,
                },
                "materials": {
                    "OXIDE": {"beta_p": 0.12, "Eth_sp": 12.0},
                    "SILICON": {"beta_p": 0.26, "Eth_sp": 10.0},
                    "SOC": {"beta_p": 0.30, "Eth_sp": 14.0},
                    "SIARC": {"beta_p": 0.24, "Eth_sp": 12.0},
                },
                "solver": {"max_reflections": 0},
            },
        },
        {
            "case_id": "narrow_angle_reflection_amplified",
            "regime": "reflection_amplified_high_sputter",
            "description": "High sputter/low passivation with narrow ion angular spread and many native reflections.",
            "overrides": {
                "process": {
                    "ionFlux": 44.0,
                    "etchantFlux": 64.0,
                    "passivationFlux": 0.35,
                    "meanEnergy_eV": 140.0,
                    "sigmaEnergy_eV": 4.0,
                    "ionExponent": 220.0,
                },
                "materials": {
                    "OXIDE": {"beta_p": 0.12, "Eth_sp": 12.0},
                    "SILICON": {"beta_p": 0.26, "Eth_sp": 10.0},
                    "SOC": {"beta_p": 0.30, "Eth_sp": 14.0},
                    "SIARC": {"beta_p": 0.24, "Eth_sp": 12.0},
                },
                "solver": {"max_reflections": 6},
            },
        },
        {
            "case_id": "broad_angle_reflection_amplified",
            "regime": "broad_angle_reflection_high_sputter",
            "description": "High sputter/low passivation with broader ion angular delivery to test sidewall impact and bottom-corner enhancement.",
            "overrides": {
                "process": {
                    "ionFlux": 40.0,
                    "etchantFlux": 62.0,
                    "passivationFlux": 0.45,
                    "meanEnergy_eV": 125.0,
                    "sigmaEnergy_eV": 12.0,
                    "ionExponent": 45.0,
                },
                "materials": {
                    "OXIDE": {"beta_p": 0.12, "Eth_sp": 12.0},
                    "SILICON": {"beta_p": 0.24, "Eth_sp": 10.0},
                    "SOC": {"beta_p": 0.28, "Eth_sp": 14.0},
                    "SIARC": {"beta_p": 0.22, "Eth_sp": 12.0},
                },
                "solver": {"max_reflections": 6},
            },
        },
        {
            "case_id": "polymer_suppressed_reflection_extreme",
            "regime": "polymer_suppressed_extreme_sputter",
            "description": "Very low passivation with high native reflections; intended as an upper-bound microtrench stress case.",
            "overrides": {
                "process": {
                    "ionFlux": 38.0,
                    "etchantFlux": 76.0,
                    "passivationFlux": 0.12,
                    "meanEnergy_eV": 120.0,
                    "sigmaEnergy_eV": 6.0,
                    "ionExponent": 120.0,
                },
                "materials": {
                    "OXIDE": {"beta_p": 0.10, "Eth_sp": 12.0},
                    "SILICON": {"beta_p": 0.30, "Eth_sp": 9.0},
                    "SOC": {"beta_p": 0.32, "Eth_sp": 12.0},
                    "SIARC": {"beta_p": 0.26, "Eth_sp": 10.0},
                },
                "solver": {"max_reflections": 8},
            },
        },
    ]


def _selected_case_definitions(case_set: str) -> list[dict[str, Any]]:
    baseline = microtrench_case_definitions()
    amplified = amplified_microtrench_case_definitions()
    if case_set == "baseline":
        return baseline
    if case_set == "amplified":
        return amplified
    if case_set == "all":
        return baseline + amplified
    raise ValueError(f"Unknown case set: {case_set}")


def _case_config(base_config: dict[str, Any], case_def: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    config = deep_merge_dicts(base_config, case_def["overrides"])
    geometry_overrides: dict[str, Any] = {}
    if args.grid_delta_nm is not None:
        geometry_overrides["grid_delta_nm"] = float(args.grid_delta_nm)
    if args.domain_width_nm is not None:
        geometry_overrides["domain_width_nm"] = float(args.domain_width_nm)
    if geometry_overrides:
        config = deep_merge_dicts(config, {"geometry": geometry_overrides})
    solver_overrides: dict[str, Any] = {}
    if args.rays_per_point is not None:
        solver_overrides["rays_per_point"] = int(args.rays_per_point)
    if args.force_max_reflections is not None:
        solver_overrides["max_reflections"] = int(args.force_max_reflections)
    if args.num_threads is not None:
        solver_overrides["num_threads"] = int(args.num_threads)
    if args.flux_engine is not None:
        solver_overrides["flux_engine"] = str(args.flux_engine)
    if solver_overrides:
        config = deep_merge_dicts(config, {"solver": solver_overrides})
    return config


def _window_microtrench_summary(run_dir: Path, case_id: str) -> pd.DataFrame:
    summary = load_yaml(run_dir / "pcm_endpoint_summary.yaml")
    timeline_csv = Path(summary["outputs"]["pcm_endpoint_window_timeline_csv"])
    df = pd.read_csv(timeline_csv)
    if df.empty:
        return pd.DataFrame()
    final_step = int(df["step_index"].max())
    final_df = df[df["step_index"] == final_step].copy()
    final_df.insert(0, "case_id", case_id)
    columns = [
        "case_id",
        "window_id",
        "group",
        "role",
        "oxide_clear_pct",
        "oxide_remaining_min_nm",
        "silicon_recess_mean_nm",
        "silicon_recess_max_nm",
        "silicon_recess_edge_max_nm",
        "silicon_recess_center_mean_nm",
        "microtrench_depth_nm",
        "microtrench_edge_to_center_ratio",
        "microtrench_confidence",
    ]
    return final_df[[column for column in columns if column in final_df.columns]]


def _summary_row(case_def: dict[str, Any], run_dir: Path, summary: dict[str, Any], transport_outputs: dict[str, str], calibration_outputs: dict[str, str]) -> dict[str, Any]:
    window_summary = _window_microtrench_summary(run_dir, str(case_def["case_id"]))
    if window_summary.empty:
        strongest = {}
    else:
        strongest = window_summary.sort_values(
            ["microtrench_depth_nm", "microtrench_confidence", "oxide_clear_pct"],
            ascending=[False, False, False],
        ).iloc[0].to_dict()

    ratio_df = pd.read_csv(transport_outputs["transport_ratio_observables_csv"])

    def ratio(name: str) -> float:
        match = ratio_df[ratio_df["observable"].astype(str) == name]
        return float(match["value"].iloc[0]) if not match.empty and str(match["value"].iloc[0]) != "" else float("nan")

    return {
        "case_id": str(case_def["case_id"]),
        "regime": str(case_def["regime"]),
        "description": str(case_def["description"]),
        "mode": summary.get("mode"),
        "process_apply_called": bool(summary.get("process_apply_called", False)),
        "calculate_flux_called": bool(summary.get("calculate_flux_called", False)),
        "final_process_time_s": summary.get("final_process_time_s"),
        "first_si_exposure_time_s": summary.get("first_si_exposure_time_s"),
        "oxide_etch_rate_A_per_s_mean_window": summary.get("oxide_etch_rate_A_per_s_mean_window"),
        "final_oxide_clear_pct_max_window": summary.get("final_oxide_clear_pct_max_window"),
        "final_silicon_recess_max_nm": summary.get("final_silicon_recess_max_nm"),
        "final_microtrench_depth_max_nm": summary.get("final_microtrench_depth_max_nm"),
        "final_sidewall_gouge_max_nm": summary.get("final_microtrench_depth_max_nm"),
        "final_microtrench_confidence_mean": summary.get("final_microtrench_confidence_mean"),
        "strongest_microtrench_window_id": strongest.get("window_id", ""),
        "strongest_microtrench_group": strongest.get("group", ""),
        "strongest_microtrench_depth_nm": strongest.get("microtrench_depth_nm", float("nan")),
        "strongest_sidewall_gouge_nm": strongest.get("microtrench_depth_nm", float("nan")),
        "strongest_microtrench_edge_recess_nm": strongest.get("silicon_recess_edge_max_nm", float("nan")),
        "strongest_microtrench_center_recess_nm": strongest.get("silicon_recess_center_mean_nm", float("nan")),
        "strongest_microtrench_oxide_clear_pct": strongest.get("oxide_clear_pct", float("nan")),
        "strongest_microtrench_confidence": strongest.get("microtrench_confidence", float("nan")),
        "ionSputterFlux_active_floor_to_sidewall": ratio("ionSputterFlux_active_floor_to_sidewall"),
        "ionSputterFlux_active_edge_to_floor": ratio("ionSputterFlux_active_edge_to_floor"),
        "ionEnhancedFlux_active_floor_to_sidewall": ratio("ionEnhancedFlux_active_floor_to_sidewall"),
        "run_dir": str(run_dir.resolve()),
        **transport_outputs,
        **calibration_outputs,
    }


def run_microtrench_regime_sweep(args: argparse.Namespace) -> dict[str, Path]:
    base_config = load_yaml(args.config)
    output_root = ensure_directory(args.output_root)
    results_dir = ensure_directory(args.results)
    case_defs = _selected_case_definitions(str(args.case_set))
    if args.case_ids:
        requested = set(str(case_id) for case_id in args.case_ids)
        case_defs = [case_def for case_def in case_defs if str(case_def["case_id"]) in requested]
        missing = requested - {str(case_def["case_id"]) for case_def in case_defs}
        if missing:
            raise ValueError(f"Unknown microtrench case IDs: {', '.join(sorted(missing))}")
    if args.max_cases is not None:
        case_defs = case_defs[: int(args.max_cases)]

    summary_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    window_frames: list[pd.DataFrame] = []

    for case_def in case_defs:
        case_id = str(case_def["case_id"])
        run_dir = ensure_directory(output_root / case_id)
        config = _case_config(base_config, case_def, args)
        config_path = run_dir / "native_pcm_config.yaml"
        write_yaml(config, config_path)
        write_yaml(case_def, run_dir / "microtrench_case_definition.yaml")

        try:
            summary_path = run_dir / "pcm_endpoint_summary.yaml"
            if args.resume and summary_path.exists():
                summary = load_yaml(summary_path)
            else:
                summary = run_native_pcm_endpoint_case(
                    config_path=config_path,
                    output_dir=run_dir,
                    case_id=None,
                    layout_id=args.layout_id,
                    chunk_time_s=float(args.chunk_time_s),
                    max_time_s=float(args.max_time_s),
                    overetch_fraction=float(args.overetch_fraction),
                    rays_per_point=None,
                    max_reflections=None,
                    num_threads=None,
                    flux_engine=None,
                    x_samples_per_window=int(args.x_samples_per_window),
                    mask_samples_per_feature=int(args.mask_samples_per_feature),
                    oxide_clear_threshold_nm=float(args.oxide_clear_threshold_nm),
                    flux_every_step=False,
                    final_flux=True,
                    save_hull=not bool(args.no_hull_export),
                    save_volume=not bool(args.no_volume_export),
                    silicon_buffer_nm=args.silicon_buffer_nm,
                )
            transport_outputs = write_transport_outputs_from_run_dir(run_dir, case_id=case_id)
            calibration_outputs = write_calibration_observable_outputs(run_dir, case_id=case_id)
            window_summary = _window_microtrench_summary(run_dir, case_id)
            if not window_summary.empty:
                window_frames.append(window_summary)
            summary_rows.append(_summary_row(case_def, run_dir, summary, transport_outputs, calibration_outputs))
            save_dataframe(pd.DataFrame(summary_rows), results_dir / "microtrench_regime_summary_partial.csv")
        except Exception as exc:
            failure_rows.append(
                {
                    "case_id": case_id,
                    "regime": str(case_def.get("regime", "")),
                    "error": str(exc),
                    "run_dir": str(run_dir.resolve()),
                }
            )
            save_dataframe(pd.DataFrame(failure_rows), results_dir / "failures.csv")
            if args.stop_on_failure:
                break

    summary_csv = results_dir / "microtrench_regime_summary.csv"
    windows_csv = results_dir / "microtrench_window_metrics.csv"
    failures_csv = results_dir / "failures.csv"
    summary_df = pd.DataFrame(summary_rows)
    save_dataframe(summary_df, summary_csv)
    save_dataframe(pd.concat(window_frames, ignore_index=True) if window_frames else pd.DataFrame(), windows_csv)
    save_dataframe(pd.DataFrame(failure_rows), failures_csv)

    manifest = {
        "mode": "native_microtrench_regime_sweep",
        "process_model_name": "ps.d2.FluorocarbonEtching",
        "process_apply_called": True,
        "calculate_flux_called": True,
        "geometry_forcing": False,
        "fallback_emulator_used": False,
        "outputs": {
            "summary_csv": str(summary_csv.resolve()),
            "window_metrics_csv": str(windows_csv.resolve()),
            "failures_csv": str(failures_csv.resolve()),
        },
        "guardrails": [
            "Microtrench/sidewall-gouge metric is measured from native geometry as edge silicon recess minus center recess.",
            "Regimes vary native sputter/energy/passivation/reflection parameters; no synthetic trench is imposed.",
            "SRIM-derived sputter curves are not yet populated, so material sputter values remain calibrated priors.",
        ],
    }
    write_yaml(manifest, results_dir / "microtrench_regime_manifest.yaml")
    write_text(
        "\n".join(
            [
                "mode: native_microtrench_regime_sweep",
                f"cases_completed: {len(summary_rows)}",
                f"cases_failed: {len(failure_rows)}",
                f"summary_csv: {summary_csv.resolve()}",
                f"window_metrics_csv: {windows_csv.resolve()}",
            ]
        )
        + "\n",
        results_dir / "microtrench_regime_log.txt",
    )
    return {"summary_csv": summary_csv, "window_metrics_csv": windows_csv, "failures_csv": failures_csv}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run native ViennaPS microtrench regime probes without geometry forcing.")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "native_pcm_transport.yaml")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "native_microtrench_regimes")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "native_microtrench_regimes")
    parser.add_argument("--layout-id", type=str, default="representative_mix")
    parser.add_argument("--case-set", choices=["baseline", "amplified", "all"], default="baseline")
    parser.add_argument("--grid-delta-nm", type=float, default=None, help="Optional geometry grid override.")
    parser.add_argument("--domain-width-nm", type=float, default=None, help="Optional domain width override.")
    parser.add_argument("--chunk-time-s", type=float, default=12.0)
    parser.add_argument("--max-time-s", type=float, default=150.0)
    parser.add_argument("--overetch-fraction", type=float, default=0.20)
    parser.add_argument("--rays-per-point", type=int, default=40)
    parser.add_argument("--force-max-reflections", type=int, default=None)
    parser.add_argument("--num-threads", type=int, default=None, help="ViennaPS thread count. Defaults to auto/all visible CPUs.")
    parser.add_argument("--flux-engine", type=str, default=None, help="ViennaPS flux engine, e.g. AUTO, CPU_TRIANGLE, or AUTO_GPU_IF_AVAILABLE.")
    parser.add_argument("--x-samples-per-window", type=int, default=31)
    parser.add_argument("--mask-samples-per-feature", type=int, default=9)
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0)
    parser.add_argument("--no-hull-export", action="store_true", help="Skip hull VTP/PVD export during fast screening.")
    parser.add_argument("--no-volume-export", action="store_true", help="Skip volume VTU/PVD export during fast screening.")
    parser.add_argument("--silicon-buffer-nm", type=float, default=None, help="Override silicon/a-Si base visual buffer height; 100 A = 10 nm.")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--case-ids", nargs="+", default=None, help="Optional subset of case IDs to run.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    return parser


def main() -> None:
    outputs = run_microtrench_regime_sweep(build_arg_parser().parse_args())
    print("Native microtrench regime sweep complete:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
