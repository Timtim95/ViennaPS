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


def default_case_definitions() -> list[dict[str, Any]]:
    return [
        {"case_id": "baseline", "knob": "baseline", "knob_value": 0.0, "overrides": {}},
        {
            "case_id": "ionExponent_low_60",
            "knob": "ionExponent",
            "knob_value": 60.0,
            "overrides": {"process": {"ionExponent": 60.0}},
        },
        {
            "case_id": "ionExponent_high_140",
            "knob": "ionExponent",
            "knob_value": 140.0,
            "overrides": {"process": {"ionExponent": 140.0}},
        },
        {
            "case_id": "sigmaEnergy_low_4",
            "knob": "sigmaEnergy_eV",
            "knob_value": 4.0,
            "overrides": {"process": {"sigmaEnergy_eV": 4.0}},
        },
        {
            "case_id": "sigmaEnergy_high_16",
            "knob": "sigmaEnergy_eV",
            "knob_value": 16.0,
            "overrides": {"process": {"sigmaEnergy_eV": 16.0}},
        },
        {
            "case_id": "maxReflections_0",
            "knob": "maxReflections",
            "knob_value": 0.0,
            "overrides": {"solver": {"max_reflections": 0}},
        },
        {
            "case_id": "maxReflections_2",
            "knob": "maxReflections",
            "knob_value": 2.0,
            "overrides": {"solver": {"max_reflections": 2}},
        },
        {
            "case_id": "passivation_low_1p4",
            "knob": "passivationFlux",
            "knob_value": 1.4,
            "overrides": {"process": {"passivationFlux": 1.4}},
        },
        {
            "case_id": "passivation_high_5p6",
            "knob": "passivationFlux",
            "knob_value": 5.6,
            "overrides": {"process": {"passivationFlux": 5.6}},
        },
        {
            "case_id": "meanEnergy_low_45",
            "knob": "meanEnergy_eV",
            "knob_value": 45.0,
            "overrides": {"process": {"meanEnergy_eV": 45.0}},
        },
        {
            "case_id": "meanEnergy_high_85",
            "knob": "meanEnergy_eV",
            "knob_value": 85.0,
            "overrides": {"process": {"meanEnergy_eV": 85.0}},
        },
    ]


def build_case_config(base_config: dict[str, Any], case_def: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    common_overrides: dict[str, Any] = {"solver": {}}
    if args.rays_per_point is not None:
        common_overrides["solver"]["rays_per_point"] = int(args.rays_per_point)
    if args.common_max_reflections is not None:
        common_overrides["solver"]["max_reflections"] = int(args.common_max_reflections)
    if args.num_threads is not None:
        common_overrides["solver"]["num_threads"] = int(args.num_threads)
    if args.flux_engine is not None:
        common_overrides["solver"]["flux_engine"] = str(args.flux_engine)
    if not common_overrides["solver"]:
        common_overrides = {}
    config = deep_merge_dicts(base_config, common_overrides)
    return deep_merge_dicts(config, dict(case_def.get("overrides", {})))


def case_summary_row(
    case_def: dict[str, Any],
    summary: dict[str, Any],
    run_dir: Path,
    transport_outputs: dict[str, str],
    calibration_outputs: dict[str, str],
) -> dict[str, Any]:
    ratios_path = Path(transport_outputs["transport_ratio_observables_csv"])
    ratios = pd.read_csv(ratios_path) if ratios_path.exists() else pd.DataFrame()

    def ratio(name: str) -> float:
        if ratios.empty:
            return float("nan")
        match = ratios[ratios["observable"].astype(str) == name]
        if match.empty:
            return float("nan")
        return float(match["value"].iloc[0])

    transport_scores = summary.get("transport_scores", {}) or {}
    return {
        "case_id": str(case_def["case_id"]),
        "knob": str(case_def["knob"]),
        "knob_value": float(case_def["knob_value"]),
        "mode": summary.get("mode"),
        "process_apply_called": bool(summary.get("process_apply_called", False)),
        "calculate_flux_called": bool(summary.get("calculate_flux_called", False)),
        "final_process_time_s": summary.get("final_process_time_s"),
        "first_si_exposure_time_s": summary.get("first_si_exposure_time_s"),
        "oxide_etch_rate_A_per_s_mean_window": summary.get("oxide_etch_rate_A_per_s_mean_window"),
        "final_oxide_clear_pct_max_window": summary.get("final_oxide_clear_pct_max_window"),
        "final_silicon_recess_max_nm": summary.get("final_silicon_recess_max_nm"),
        "bottom_to_sidewall_ionEnhanced_ratio": transport_scores.get("bottom_to_sidewall_ionEnhanced_ratio"),
        "dense_iso_ionEnhanced_divergence": transport_scores.get("dense_iso_ionEnhanced_divergence"),
        "polymer_divergence": transport_scores.get("polymer_divergence"),
        "ionSputterFlux_active_floor_to_sidewall": ratio("ionSputterFlux_active_floor_to_sidewall"),
        "ionSputterFlux_corner_to_floor": ratio("ionSputterFlux_corner_to_floor"),
        "ionSputterFlux_active_edge_to_floor": ratio("ionSputterFlux_active_edge_to_floor"),
        "ionEnhancedFlux_active_floor_to_sidewall": ratio("ionEnhancedFlux_active_floor_to_sidewall"),
        "ionEnhancedFlux_corner_to_floor": ratio("ionEnhancedFlux_corner_to_floor"),
        "ionEnhancedFlux_active_edge_to_floor": ratio("ionEnhancedFlux_active_edge_to_floor"),
        "polyFlux_shoulder_to_floor": ratio("polyFlux_shoulder_to_floor"),
        "polyFlux_shoulder_to_active_floor": ratio("polyFlux_shoulder_to_active_floor"),
        "run_dir": str(run_dir.resolve()),
        **transport_outputs,
        **calibration_outputs,
    }


def run_native_angular_reflection_sweep(args: argparse.Namespace) -> dict[str, Path]:
    base_config = load_yaml(args.config)
    output_root = ensure_directory(args.output_root)
    results_dir = ensure_directory(args.results)
    case_defs = default_case_definitions()
    if args.max_cases is not None:
        case_defs = case_defs[: int(args.max_cases)]

    case_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    case_manifest_rows: list[dict[str, Any]] = []

    for case_def in case_defs:
        case_id = str(case_def["case_id"])
        run_dir = ensure_directory(output_root / case_id)
        case_config = build_case_config(base_config, case_def, args)
        config_path = run_dir / "native_pcm_config.yaml"
        write_yaml(case_config, config_path)
        write_yaml(case_def, run_dir / "sweep_case_definition.yaml")
        case_manifest_rows.append(
            {
                "case_id": case_id,
                "knob": str(case_def["knob"]),
                "knob_value": float(case_def["knob_value"]),
                "config_yaml": str(config_path.resolve()),
                "run_dir": str(run_dir.resolve()),
            }
        )
        save_dataframe(pd.DataFrame(case_manifest_rows), results_dir / "sweep_cases.csv")

        summary_path = run_dir / "pcm_endpoint_summary.yaml"
        try:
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
            case_rows.append(case_summary_row(case_def, summary, run_dir, transport_outputs, calibration_outputs))
            save_dataframe(pd.DataFrame(case_rows), results_dir / "angular_reflection_sweep_summary_partial.csv")
        except Exception as exc:
            failure_rows.append(
                {
                    "case_id": case_id,
                    "knob": str(case_def["knob"]),
                    "knob_value": float(case_def["knob_value"]),
                    "error": str(exc),
                    "run_dir": str(run_dir.resolve()),
                }
            )
            save_dataframe(pd.DataFrame(failure_rows), results_dir / "failures.csv")
            if args.stop_on_failure:
                break

    summary_csv = results_dir / "angular_reflection_sweep_summary.csv"
    failures_csv = results_dir / "failures.csv"
    transport_csv = results_dir / "transport_observables_all_cases.csv"
    calibration_csv = results_dir / "calibration_observables_all_cases.csv"
    save_dataframe(pd.DataFrame(case_rows), summary_csv)
    save_dataframe(pd.DataFrame(failure_rows), failures_csv)

    transport_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    for row in case_rows:
        transport_path = Path(row["transport_observables_csv"])
        ratio_path = Path(row["transport_ratio_observables_csv"])
        calibration_path = Path(row["calibration_observables_csv"])
        if transport_path.exists():
            transport_frames.append(pd.read_csv(transport_path))
        if ratio_path.exists():
            transport_frames.append(pd.read_csv(ratio_path))
        if calibration_path.exists():
            calibration_frames.append(pd.read_csv(calibration_path))
    save_dataframe(pd.concat(transport_frames, ignore_index=True) if transport_frames else pd.DataFrame(), transport_csv)
    save_dataframe(pd.concat(calibration_frames, ignore_index=True) if calibration_frames else pd.DataFrame(), calibration_csv)

    manifest = {
        "mode": "native_angular_reflection_observability_sweep",
        "process_model_name": "ps.d2.FluorocarbonEtching",
        "process_apply_called": True,
        "calculate_flux_called": True,
        "geometry_forcing": False,
        "fallback_emulator_used": False,
        "config": str(Path(args.config).resolve()),
        "outputs": {
            "summary_csv": str(summary_csv.resolve()),
            "sweep_cases_csv": str((results_dir / "sweep_cases.csv").resolve()),
            "transport_observables_all_cases_csv": str(transport_csv.resolve()),
            "calibration_observables_all_cases_csv": str(calibration_csv.resolve()),
            "failures_csv": str(failures_csv.resolve()),
        },
        "guardrails": [
            "This sweep audits native angular/reflection/passivation sensitivity.",
            "It does not apply ARDE, charging, microtrench, taper, or bow geometry forcing.",
            "Transport observables and calibration observables are stored separately.",
        ],
    }
    write_yaml(manifest, results_dir / "angular_reflection_sweep_manifest.yaml")
    write_text(
        "\n".join(
            [
                "mode: native_angular_reflection_observability_sweep",
                f"cases_completed: {len(case_rows)}",
                f"cases_failed: {len(failure_rows)}",
                f"summary_csv: {summary_csv.resolve()}",
                f"transport_observables_all_cases_csv: {transport_csv.resolve()}",
                f"calibration_observables_all_cases_csv: {calibration_csv.resolve()}",
            ]
        )
        + "\n",
        results_dir / "angular_reflection_sweep_log.txt",
    )
    return {
        "summary_csv": summary_csv,
        "transport_csv": transport_csv,
        "calibration_csv": calibration_csv,
        "failures_csv": failures_csv,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run native angular/reflection/passivation observability sweep.")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "native_pcm_transport.yaml")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "native_transport_observability" / "angular_reflection_sweep")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "native_transport_observability" / "angular_reflection_sweep")
    parser.add_argument("--layout-id", type=str, default="representative_mix")
    parser.add_argument("--chunk-time-s", type=float, default=12.0)
    parser.add_argument("--max-time-s", type=float, default=36.0)
    parser.add_argument("--overetch-fraction", type=float, default=0.15)
    parser.add_argument("--rays-per-point", type=int, default=20)
    parser.add_argument("--common-max-reflections", type=int, default=1)
    parser.add_argument("--num-threads", type=int, default=None, help="ViennaPS thread count. Defaults to auto/all visible CPUs.")
    parser.add_argument("--flux-engine", type=str, default=None, help="ViennaPS flux engine, e.g. AUTO, CPU_TRIANGLE, or AUTO_GPU_IF_AVAILABLE.")
    parser.add_argument("--x-samples-per-window", type=int, default=17)
    parser.add_argument("--mask-samples-per-feature", type=int, default=9)
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0)
    parser.add_argument("--no-hull-export", action="store_true", help="Skip hull VTP/PVD export during fast screening.")
    parser.add_argument("--no-volume-export", action="store_true", help="Skip volume VTU/PVD export during fast screening.")
    parser.add_argument("--silicon-buffer-nm", type=float, default=None, help="Override silicon/a-Si base visual buffer height; 100 A = 10 nm.")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    return parser


def main() -> None:
    outputs = run_native_angular_reflection_sweep(build_arg_parser().parse_args())
    print("Native angular/reflection observability sweep complete:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
