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
from native_pcm_utils import (
    build_pcm_line_stack,
    load_pcm_config,
    material_lengths_by_label,
    pcm_mask_observables,
    pcm_transport_scores,
    pcm_window_observables,
    save_pcm_domain_meshes,
    select_pcm_case_config,
)
from native_profile_utils import write_pvd_collection
from native_runtime import runtime_metadata
from pcm_transport_characterization_suite import _calculate_and_write_flux
from run_native_explicit_line_case import _build_material_legend, build_process, viennaps_required


def _with_duration(case_config: dict[str, Any], duration_s: float) -> dict[str, Any]:
    return deep_merge_dicts(case_config, {"process": {"duration_s": float(duration_s)}})


def _with_solver_overrides(
    case_config: dict[str, Any],
    rays_per_point: int | None,
    max_reflections: int | None,
    num_threads: int | None = None,
    flux_engine: str | None = None,
) -> dict[str, Any]:
    solver: dict[str, Any] = {}
    if rays_per_point is not None:
        solver["rays_per_point"] = int(rays_per_point)
    if max_reflections is not None:
        solver["max_reflections"] = int(max_reflections)
    if num_threads is not None:
        solver["num_threads"] = int(num_threads)
    if flux_engine is not None:
        solver["flux_engine"] = str(flux_engine)
    return deep_merge_dicts(case_config, {"solver": solver}) if solver else case_config


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Expected a boolean value, got `{value}`.")


def _aggregate_window_rows(
    window_df: pd.DataFrame,
    step_index: int,
    prefix: str,
    process_time_s: float,
    surface_vtp: Path,
    volume_vtu: Path | None,
    samples_csv: Path,
) -> dict[str, Any]:
    clear_rows = window_df[window_df["oxide_clear_fraction"].astype(float) > 0.0] if not window_df.empty else pd.DataFrame()
    if clear_rows.empty:
        first_window_id = ""
        first_group = ""
    else:
        first_clear = clear_rows.sort_values(
            ["oxide_clear_fraction", "oxide_remaining_mean_nm", "oxide_remaining_min_nm"],
            ascending=[False, True, True],
        ).iloc[0]
        first_window_id = str(first_clear["window_id"])
        first_group = str(first_clear["group"])
    return {
        "step_index": int(step_index),
        "prefix": prefix,
        "process_time_s": float(process_time_s),
        "window_count": int(len(window_df)),
        "oxide_remaining_mean_nm": float(window_df["oxide_remaining_mean_nm"].mean()) if not window_df.empty else 0.0,
        "oxide_remaining_min_nm": float(window_df["oxide_remaining_min_nm"].min()) if not window_df.empty else 0.0,
        "oxide_removed_mean_nm": float(window_df["oxide_removed_mean_nm"].mean()) if not window_df.empty else 0.0,
        "oxide_clear_pct_mean_window": float(window_df["oxide_clear_pct"].mean()) if not window_df.empty else 0.0,
        "oxide_clear_pct_max_window": float(window_df["oxide_clear_pct"].max()) if not window_df.empty else 0.0,
        "first_si_exposure_detected": bool(not clear_rows.empty),
        "first_si_exposure_window_id": first_window_id,
        "first_si_exposure_group": first_group,
        "silicon_recess_mean_nm": float(window_df["silicon_recess_mean_nm"].mean()) if not window_df.empty else 0.0,
        "silicon_recess_max_nm": float(window_df["silicon_recess_max_nm"].max()) if not window_df.empty else 0.0,
        "microtrench_depth_max_nm": float(window_df["microtrench_depth_nm"].max()) if "microtrench_depth_nm" in window_df and not window_df.empty else 0.0,
        "microtrench_depth_mean_nm": float(window_df["microtrench_depth_nm"].mean()) if "microtrench_depth_nm" in window_df and not window_df.empty else 0.0,
        "microtrench_confidence_mean": float(window_df["microtrench_confidence"].mean()) if "microtrench_confidence" in window_df and not window_df.empty else 0.0,
        "metric_confidence_mean": float(window_df["metric_confidence"].mean()) if not window_df.empty else 0.0,
        "surface_vtp": str(surface_vtp.resolve()),
        "volume_vtu": str(volume_vtu.resolve()) if volume_vtu is not None else "",
        "window_samples_csv": str(samples_csv.resolve()),
    }


def _aggregate_mask_rows(mask_df: pd.DataFrame, samples_csv: Path) -> dict[str, Any]:
    if mask_df.empty:
        return {
            "mask_feature_count": 0,
            "siarc_remaining_mean_nm": float("nan"),
            "soc_remaining_mean_nm": float("nan"),
            "siarc_loss_mean_nm": float("nan"),
            "soc_loss_mean_nm": float("nan"),
            "total_mask_loss_mean_nm": float("nan"),
            "mask_metric_confidence_mean": 0.0,
            "mask_samples_csv": str(samples_csv.resolve()),
        }

    weights = mask_df["sample_count"].astype(float) if "sample_count" in mask_df.columns else pd.Series([1.0] * len(mask_df))

    def weighted_mean(column: str) -> float:
        if column not in mask_df.columns:
            return float("nan")
        values = mask_df[column].astype(float)
        valid = values.notna()
        if not bool(valid.any()):
            return float("nan")
        valid_weights = weights.loc[valid].astype(float)
        if float(valid_weights.sum()) <= 0.0:
            return float(values.loc[valid].mean())
        return float((values.loc[valid] * valid_weights).sum() / valid_weights.sum())

    return {
        "mask_feature_count": int(len(mask_df)),
        "siarc_remaining_mean_nm": weighted_mean("siarc_remaining_mean_nm"),
        "soc_remaining_mean_nm": weighted_mean("soc_remaining_mean_nm"),
        "siarc_loss_mean_nm": weighted_mean("siarc_loss_mean_nm"),
        "soc_loss_mean_nm": weighted_mean("soc_loss_mean_nm"),
        "total_mask_loss_mean_nm": weighted_mean("total_mask_loss_mean_nm"),
        "mask_metric_confidence_mean": weighted_mean("mask_metric_confidence"),
        "mask_samples_csv": str(samples_csv.resolve()),
    }


def run_native_pcm_endpoint_case(
    *,
    config_path: Path,
    output_dir: Path,
    case_id: str | None,
    layout_id: str | None,
    chunk_time_s: float,
    max_time_s: float,
    overetch_fraction: float,
    rays_per_point: int | None,
    max_reflections: int | None,
    num_threads: int | None,
    flux_engine: str | None,
    x_samples_per_window: int,
    mask_samples_per_feature: int,
    oxide_clear_threshold_nm: float,
    flux_every_step: bool,
    final_flux: bool,
    save_hull: bool = True,
    save_volume: bool = True,
    silicon_buffer_nm: float | None = None,
) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)
    config = load_pcm_config(config_path)
    case_config, case_meta = select_pcm_case_config(config, case_id)
    case_config = _with_solver_overrides(
        case_config,
        rays_per_point,
        max_reflections,
        num_threads=num_threads,
        flux_engine=flux_engine,
    )
    if silicon_buffer_nm is not None:
        case_config = deep_merge_dicts(case_config, {"stack": {"silicon_buffer_nm": float(silicon_buffer_nm)}})
    output_dir = ensure_directory(output_dir)
    geometry_dir = ensure_directory(output_dir / "geometry_outputs")
    transport_dir = ensure_directory(output_dir / "transport_outputs")
    metrics_dir = ensure_directory(output_dir / "metric_extractors")

    domain, stack_summary, case_config = build_pcm_line_stack(case_config, layout_id=layout_id)
    material_legend = _build_material_legend(domain, case_config)
    write_yaml({"materials": material_legend}, output_dir / "material_id_legend.yaml")

    surface_series: list[tuple[float, Path]] = []
    hull_series: list[tuple[float, Path]] = []
    volume_series: list[tuple[float, Path]] = []
    timeline_rows: list[dict[str, Any]] = []
    window_timeline_parts: list[pd.DataFrame] = []
    mask_timeline_parts: list[pd.DataFrame] = []
    flux_outputs: list[dict[str, Any]] = []

    elapsed_s = 0.0
    first_si_exposure_time_s: float | None = None
    overetch_stop_time_s: float | None = None

    def save_step(step_index: int, prefix: str) -> dict[str, Any]:
        mesh_paths = save_pcm_domain_meshes(domain, geometry_dir, prefix, save_hull=save_hull, save_volume=save_volume)
        surface_series.append((elapsed_s, mesh_paths["surface_vtp"]))
        if mesh_paths["hull_vtp"] is not None:
            hull_series.append((elapsed_s, mesh_paths["hull_vtp"]))
        if mesh_paths["volume_vtu"] is not None:
            volume_series.append((elapsed_s, mesh_paths["volume_vtu"]))
        samples_path = metrics_dir / f"{prefix}_pcm_endpoint_samples.csv"
        window_df = pcm_window_observables(
            surface_mesh=domain.getSurfaceMesh(),
            case_config=case_config,
            stack_summary=stack_summary,
            material_legend=material_legend,
            process_time_s=elapsed_s,
            output_samples_path=samples_path,
            x_samples_per_window=x_samples_per_window,
            oxide_clear_threshold_nm=oxide_clear_threshold_nm,
        )
        window_df.insert(0, "step_index", int(step_index))
        window_df.insert(1, "prefix", prefix)
        window_timeline_parts.append(window_df)
        mask_samples_path = metrics_dir / f"{prefix}_pcm_mask_samples.csv"
        mask_df = pcm_mask_observables(
            surface_mesh=domain.getSurfaceMesh(),
            case_config=case_config,
            stack_summary=stack_summary,
            material_legend=material_legend,
            process_time_s=elapsed_s,
            output_samples_path=mask_samples_path,
            x_samples_per_feature=mask_samples_per_feature,
        )
        mask_df.insert(0, "step_index", int(step_index))
        mask_df.insert(1, "prefix", prefix)
        mask_timeline_parts.append(mask_df)
        row = _aggregate_window_rows(
            window_df=window_df,
            step_index=step_index,
            prefix=prefix,
            process_time_s=elapsed_s,
            surface_vtp=mesh_paths["surface_vtp"],
            volume_vtu=mesh_paths["volume_vtu"],
            samples_csv=samples_path,
        )
        row.update(_aggregate_mask_rows(mask_df, mask_samples_path))
        row["process_apply_called"] = bool(step_index > 0)
        row["material_surface_lengths_nm"] = material_lengths_by_label(domain.getSurfaceMesh(), material_legend)
        timeline_rows.append(row)
        return row

    save_step(0, "step_000")

    step_index = 0
    while elapsed_s < max_time_s - 1.0e-9:
        if overetch_stop_time_s is not None and elapsed_s >= overetch_stop_time_s - 1.0e-9:
            break

        step_index += 1
        next_target_s = elapsed_s + float(chunk_time_s)
        if overetch_stop_time_s is not None:
            next_target_s = min(next_target_s, overetch_stop_time_s)
        step_duration_s = min(float(max_time_s) - elapsed_s, next_target_s - elapsed_s)
        if step_duration_s <= 1.0e-9:
            break

        step_config = _with_duration(case_config, step_duration_s)
        process = build_process(domain, step_config)
        if flux_every_step:
            flux_result = _calculate_and_write_flux(
                module=module,
                domain=domain,
                case_config=case_config,
                stack_summary=stack_summary,
                output_dir=ensure_directory(transport_dir / f"step_{step_index:03d}_pre_apply"),
                prefix=f"step_{step_index:03d}_pre_apply",
            )
            flux_outputs.append({"process_time_s": float(elapsed_s), **flux_result})

        process.apply()
        elapsed_s += step_duration_s
        row = save_step(step_index, f"step_{step_index:03d}")

        if first_si_exposure_time_s is None and bool(row["first_si_exposure_detected"]):
            first_si_exposure_time_s = float(elapsed_s)
            overetch_stop_time_s = min(float(max_time_s), first_si_exposure_time_s * (1.0 + float(overetch_fraction)))

    timeline_df = pd.DataFrame(timeline_rows)
    window_timeline_df = pd.concat(window_timeline_parts, ignore_index=True) if window_timeline_parts else pd.DataFrame()
    mask_timeline_df = pd.concat(mask_timeline_parts, ignore_index=True) if mask_timeline_parts else pd.DataFrame()
    timeline_csv = output_dir / "pcm_endpoint_timeline.csv"
    window_timeline_csv = output_dir / "pcm_endpoint_window_timeline.csv"
    mask_timeline_csv = output_dir / "pcm_mask_timeline.csv"
    save_dataframe(timeline_df.drop(columns=["material_surface_lengths_nm"], errors="ignore"), timeline_csv)
    save_dataframe(window_timeline_df, window_timeline_csv)
    save_dataframe(mask_timeline_df, mask_timeline_csv)
    if flux_outputs:
        save_dataframe(pd.DataFrame(flux_outputs), output_dir / "flux_outputs.csv")

    surface_pvd = write_pvd_collection(geometry_dir / "pcm_endpoint_surface_timeseries.pvd", surface_series)
    hull_pvd = write_pvd_collection(geometry_dir / "pcm_endpoint_hull_timeseries.pvd", hull_series) if hull_series else None
    volume_pvd = write_pvd_collection(geometry_dir / "pcm_endpoint_volume_timeseries.pvd", volume_series) if volume_series else None

    final_flux_outputs: dict[str, Any] = {}
    final_scores: dict[str, Any] = {}
    if final_flux:
        final_flux_outputs = _calculate_and_write_flux(
            module=module,
            domain=domain,
            case_config=case_config,
            stack_summary=stack_summary,
            output_dir=ensure_directory(transport_dir / "final"),
            prefix="final",
        )
        flux_summary = pd.read_csv(final_flux_outputs["pcm_flux_summary_csv"])
        final_scores = pcm_transport_scores(flux_summary, window_timeline_df[window_timeline_df["step_index"] == step_index])

    final_row = timeline_rows[-1]
    final_material_lengths = final_row.get("material_surface_lengths_nm", {})
    mean_removed = float(final_row["oxide_removed_mean_nm"])
    etch_rate_a_per_s = 10.0 * mean_removed / max(float(final_row["process_time_s"]), 1.0e-9)
    summary = {
        "mode": "native_viennaps_pcm_endpoint",
        "case_id": case_meta["case_id"],
        "case_description": case_meta["description"],
        "layout_id": stack_summary["layout_id"],
        "process_model_name": "ps.d2.FluorocarbonEtching",
        "process_apply_called": bool(step_index > 0),
        "calculate_flux_called": bool(flux_every_step or final_flux),
        "endpoint_detection": "sampled PCM exposed-field oxide remaining from native surface mesh",
        "chunk_time_s": float(chunk_time_s),
        "max_time_s": float(max_time_s),
        "overetch_fraction": float(overetch_fraction),
        "oxide_clear_threshold_nm": float(oxide_clear_threshold_nm),
        "first_si_exposure_time_s": first_si_exposure_time_s,
        "overetch_stop_time_s": overetch_stop_time_s,
        "final_process_time_s": float(final_row["process_time_s"]),
        "final_oxide_clear_pct_mean_window": float(final_row["oxide_clear_pct_mean_window"]),
        "final_oxide_clear_pct_max_window": float(final_row["oxide_clear_pct_max_window"]),
        "final_oxide_remaining_mean_nm": float(final_row["oxide_remaining_mean_nm"]),
        "final_oxide_remaining_min_nm": float(final_row["oxide_remaining_min_nm"]),
        "final_silicon_recess_max_nm": float(final_row["silicon_recess_max_nm"]),
        "final_microtrench_depth_max_nm": float(final_row.get("microtrench_depth_max_nm", 0.0)),
        "final_microtrench_depth_mean_nm": float(final_row.get("microtrench_depth_mean_nm", 0.0)),
        "final_microtrench_confidence_mean": float(final_row.get("microtrench_confidence_mean", 0.0)),
        "final_siarc_remaining_mean_nm": float(final_row.get("siarc_remaining_mean_nm", float("nan"))),
        "final_soc_remaining_mean_nm": float(final_row.get("soc_remaining_mean_nm", float("nan"))),
        "final_siarc_loss_mean_nm": float(final_row.get("siarc_loss_mean_nm", float("nan"))),
        "final_soc_loss_mean_nm": float(final_row.get("soc_loss_mean_nm", float("nan"))),
        "final_total_mask_loss_mean_nm": float(final_row.get("total_mask_loss_mean_nm", float("nan"))),
        "final_mask_metric_confidence_mean": float(final_row.get("mask_metric_confidence_mean", 0.0)),
        "oxide_etch_rate_A_per_s_mean_window": float(etch_rate_a_per_s),
        "step_count": int(step_index),
        "transport_scores": final_scores,
        "final_material_surface_lengths_nm": final_material_lengths,
        "geometry": case_config["geometry"],
        "stack_summary": stack_summary,
        "process": case_config["process"],
        "solver": case_config["solver"],
        "native_runtime": runtime_metadata(module, case_config["solver"]),
        "export_settings": {
            "save_surface": True,
            "save_hull": bool(save_hull),
            "save_volume": bool(save_volume),
        },
        "outputs": {
            "pcm_endpoint_timeline_csv": str(timeline_csv.resolve()),
            "pcm_endpoint_window_timeline_csv": str(window_timeline_csv.resolve()),
            "pcm_mask_timeline_csv": str(mask_timeline_csv.resolve()),
            "endpoint_surface_timeseries": str(surface_pvd.resolve()),
            "endpoint_hull_timeseries": str(hull_pvd.resolve()) if hull_pvd is not None else "",
            "endpoint_volume_timeseries": str(volume_pvd.resolve()) if volume_pvd is not None else "",
            "final_surface_vtp": str(final_row["surface_vtp"]),
            "final_volume_vtu": str(final_row["volume_vtu"]),
            "material_id_legend": str((output_dir / "material_id_legend.yaml").resolve()),
            "final_flux_outputs": final_flux_outputs,
        },
        "notes": [
            "This runner advances the native ViennaPS domain in chunks and does not use a precomputed endpoint time.",
            "First silicon exposure is inferred when any sampled PCM window has oxide remaining at or below threshold.",
            "The primary review artifacts are ParaView-readable PVD/VTP/VTU files and temporal CSV observables.",
            "No fallback emulator, ARDE forcing, charging forcing, taper forcing, or loading correction is used.",
        ],
    }
    write_yaml(summary, output_dir / "pcm_endpoint_summary.yaml")
    write_text(
        "\n".join(
            [
                "mode: native_viennaps_pcm_endpoint",
                f"case_id: {summary['case_id']}",
                f"layout_id: {summary['layout_id']}",
                "process_model_name: ps.d2.FluorocarbonEtching",
                f"process_apply_called: {summary['process_apply_called']}",
                f"chunk_time_s: {chunk_time_s}",
                f"max_time_s: {max_time_s}",
                f"first_si_exposure_time_s: {first_si_exposure_time_s}",
                f"overetch_stop_time_s: {overetch_stop_time_s}",
                f"final_process_time_s: {summary['final_process_time_s']}",
                f"final_oxide_clear_pct_max_window: {summary['final_oxide_clear_pct_max_window']:.3f}",
                f"final_oxide_remaining_min_nm: {summary['final_oxide_remaining_min_nm']:.3f}",
                f"final_silicon_recess_max_nm: {summary['final_silicon_recess_max_nm']:.3f}",
                f"final_microtrench_depth_max_nm: {summary['final_microtrench_depth_max_nm']:.3f}",
                f"final_siarc_loss_mean_nm: {summary['final_siarc_loss_mean_nm']:.3f}",
                f"final_soc_loss_mean_nm: {summary['final_soc_loss_mean_nm']:.3f}",
                f"endpoint_volume_timeseries: {summary['outputs']['endpoint_volume_timeseries']}",
            ]
        ),
        output_dir / "pcm_endpoint_log.txt",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a native ViennaPS PCM line-tone domain to endpoint.")
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "native_pcm_transport.yaml"))
    parser.add_argument("--case-id", type=str, default="baseline")
    parser.add_argument("--layout-id", type=str, default="representative_mix")
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "runs" / "native_pcm_endpoint" / "baseline"))
    parser.add_argument("--chunk-time-s", type=float, default=12.0)
    parser.add_argument("--max-time-s", type=float, default=150.0)
    parser.add_argument("--overetch-fraction", type=float, default=0.15)
    parser.add_argument("--rays-per-point", type=int, default=None)
    parser.add_argument("--max-reflections", type=int, default=None)
    parser.add_argument("--num-threads", type=int, default=None, help="ViennaPS thread count. Defaults to auto/all visible CPUs.")
    parser.add_argument("--flux-engine", type=str, default=None, help="ViennaPS flux engine, e.g. AUTO, CPU_TRIANGLE, or AUTO_GPU_IF_AVAILABLE.")
    parser.add_argument("--x-samples-per-window", type=int, default=21)
    parser.add_argument("--mask-samples-per-feature", type=int, default=9)
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0)
    parser.add_argument("--flux-every-step", action="store_true")
    parser.add_argument("--no-final-flux", action="store_true")
    parser.add_argument("--save-hull", type=str, default="true", help="Write ParaView hull VTP/PVD files.")
    parser.add_argument("--save-volume", type=str, default="true", help="Write volume VTU/PVD files. Use false for fast screening.")
    parser.add_argument("--silicon-buffer-nm", type=float, default=None, help="Override silicon/a-Si base visual buffer height; 100 A = 10 nm.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    case_id = args.case_id.strip() if args.case_id else None
    layout_id = args.layout_id.strip() if args.layout_id else None
    summary = run_native_pcm_endpoint_case(
        config_path=Path(args.config),
        output_dir=Path(args.output_dir),
        case_id=case_id,
        layout_id=layout_id,
        chunk_time_s=float(args.chunk_time_s),
        max_time_s=float(args.max_time_s),
        overetch_fraction=float(args.overetch_fraction),
        rays_per_point=args.rays_per_point,
        max_reflections=args.max_reflections,
        num_threads=args.num_threads,
        flux_engine=args.flux_engine,
        x_samples_per_window=int(args.x_samples_per_window),
        mask_samples_per_feature=int(args.mask_samples_per_feature),
        oxide_clear_threshold_nm=float(args.oxide_clear_threshold_nm),
        flux_every_step=bool(args.flux_every_step),
        final_flux=not bool(args.no_final_flux),
        save_hull=_parse_bool(args.save_hull),
        save_volume=_parse_bool(args.save_volume),
        silicon_buffer_nm=args.silicon_buffer_nm,
    )
    print(f"Native PCM endpoint run completed: {summary['case_id']} / {summary['layout_id']}")
    print(f"Summary: {Path(args.output_dir) / 'pcm_endpoint_summary.yaml'}")


if __name__ == "__main__":
    main()
