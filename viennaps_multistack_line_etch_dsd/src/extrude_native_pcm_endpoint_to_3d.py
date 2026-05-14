from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import deep_merge_dicts, ensure_directory, save_dataframe, write_text, write_yaml
from native_pcm_utils import (
    build_pcm_line_stack,
    load_pcm_config,
    material_lengths_by_label,
    pcm_window_observables,
    select_pcm_case_config,
)
from native_profile_utils import write_pvd_collection
from run_native_explicit_line_case import _build_material_legend, build_process, viennaps_required


def _with_duration(case_config: dict[str, Any], duration_s: float) -> dict[str, Any]:
    return deep_merge_dicts(case_config, {"process": {"duration_s": float(duration_s)}})


def _with_solver_overrides(
    case_config: dict[str, Any],
    rays_per_point: int | None,
    max_reflections: int | None,
) -> dict[str, Any]:
    solver: dict[str, Any] = {}
    if rays_per_point is not None:
        solver["rays_per_point"] = int(rays_per_point)
    if max_reflections is not None:
        solver["max_reflections"] = int(max_reflections)
    return deep_merge_dicts(case_config, {"solver": solver}) if solver else case_config


def _save_2d_domain_state(module: Any, domain: Any, output_dir: Path, prefix: str) -> Path:
    state_path = output_dir / f"{prefix}_domain_state.vpsd"
    writer = module.d2.Writer(domain, str(state_path))
    writer.apply()
    return state_path


def _extrude_domain_to_3d(
    module: Any,
    domain_2d: Any,
    *,
    length_nm: float,
) -> Any:
    extruded = module.d3.Domain()
    half_length = 0.5 * float(length_nm)
    boundary_conditions = [
        module.ls.BoundaryConditionEnum.REFLECTIVE_BOUNDARY,
        module.ls.BoundaryConditionEnum.REFLECTIVE_BOUNDARY,
        module.ls.BoundaryConditionEnum.INFINITE_BOUNDARY,
    ]
    module.Extrude(domain_2d, extruded, [-half_length, half_length], 1, boundary_conditions).apply()
    return extruded


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Unsupported boolean value: {value}")


def _save_3d_meshes(domain_3d: Any, output_dir: Path, prefix: str, *, save_volume: bool) -> dict[str, Path | None]:
    surface = output_dir / f"{prefix}_surface_interfaces.vtp"
    hull = output_dir / f"{prefix}_hull"
    domain_3d.saveSurfaceMesh(str(surface), True)
    domain_3d.saveHullMesh(str(hull), 0.0)
    volume_vtu: Path | None = None
    if save_volume:
        volume = output_dir / f"{prefix}_volume"
        domain_3d.saveVolumeMesh(str(volume))
        volume_vtu = output_dir / f"{prefix}_volume_volume.vtu"
    return {
        "surface_vtp": surface,
        "hull_vtp": hull.with_suffix(".vtp"),
        "volume_vtu": volume_vtu,
    }


def extrude_native_pcm_endpoint_to_3d(args: argparse.Namespace) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)
    config = load_pcm_config(Path(args.config))
    case_config, case_meta = select_pcm_case_config(config, args.case_id)
    case_config = _with_solver_overrides(case_config, args.rays_per_point, args.max_reflections)
    save_volume = _parse_bool(args.save_volume)

    output_dir = ensure_directory(args.output_dir)
    geometry_dir = ensure_directory(output_dir / "geometry_outputs")
    states_dir = ensure_directory(output_dir / "domain_states_2d")
    metrics_dir = ensure_directory(output_dir / "metric_extractors")

    domain, stack_summary, case_config = build_pcm_line_stack(case_config, layout_id=args.layout_id)
    material_legend = _build_material_legend(domain, case_config)
    write_yaml({"materials": material_legend}, output_dir / "material_id_legend.yaml")

    surface_series: list[tuple[float, Path]] = []
    hull_series: list[tuple[float, Path]] = []
    volume_series: list[tuple[float, Path]] = []
    timeline_rows: list[dict[str, Any]] = []
    window_timeline_parts: list[pd.DataFrame] = []
    domain_state_rows: list[dict[str, Any]] = []

    elapsed_s = 0.0
    first_si_exposure_time_s: float | None = None
    overetch_stop_time_s: float | None = None

    def save_step(step_index: int, prefix: str) -> dict[str, Any]:
        state_path = _save_2d_domain_state(module, domain, states_dir, prefix)
        domain_state_rows.append(
            {
                "step_index": int(step_index),
                "prefix": prefix,
                "process_time_s": float(elapsed_s),
                "domain_state_2d_vpsd": str(state_path.resolve()),
            }
        )
        extruded = _extrude_domain_to_3d(module, domain, length_nm=args.length_nm)
        mesh_paths = _save_3d_meshes(extruded, geometry_dir, prefix, save_volume=save_volume)
        surface_series.append((elapsed_s, mesh_paths["surface_vtp"]))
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
            x_samples_per_window=int(args.x_samples_per_window),
            oxide_clear_threshold_nm=float(args.oxide_clear_threshold_nm),
        )
        window_df.insert(0, "step_index", int(step_index))
        window_df.insert(1, "prefix", prefix)
        window_timeline_parts.append(window_df)
        clear_rows = window_df[window_df["oxide_clear_fraction"].astype(float) > 0.0] if not window_df.empty else pd.DataFrame()
        row = {
            "step_index": int(step_index),
            "prefix": prefix,
            "process_time_s": float(elapsed_s),
            "process_apply_called": bool(step_index > 0),
            "window_count": int(len(window_df)),
            "oxide_remaining_mean_nm": float(window_df["oxide_remaining_mean_nm"].mean()) if not window_df.empty else 0.0,
            "oxide_remaining_min_nm": float(window_df["oxide_remaining_min_nm"].min()) if not window_df.empty else 0.0,
            "oxide_removed_mean_nm": float(window_df["oxide_removed_mean_nm"].mean()) if not window_df.empty else 0.0,
            "oxide_clear_pct_mean_window": float(window_df["oxide_clear_pct"].mean()) if not window_df.empty else 0.0,
            "oxide_clear_pct_max_window": float(window_df["oxide_clear_pct"].max()) if not window_df.empty else 0.0,
            "first_si_exposure_detected": bool(not clear_rows.empty),
            "silicon_recess_mean_nm": float(window_df["silicon_recess_mean_nm"].mean()) if not window_df.empty else 0.0,
            "silicon_recess_max_nm": float(window_df["silicon_recess_max_nm"].max()) if not window_df.empty else 0.0,
            "metric_confidence_mean": float(window_df["metric_confidence"].mean()) if not window_df.empty else 0.0,
            "material_surface_lengths_nm": material_lengths_by_label(domain.getSurfaceMesh(), material_legend),
            "domain_state_2d_vpsd": str(state_path.resolve()),
            "surface_vtp": str(mesh_paths["surface_vtp"].resolve()),
            "hull_vtp": str(mesh_paths["hull_vtp"].resolve()),
            "volume_vtu": str(mesh_paths["volume_vtu"].resolve()) if mesh_paths["volume_vtu"] is not None else "",
            "window_samples_csv": str(samples_path.resolve()),
        }
        timeline_rows.append(row)
        return row

    save_step(0, "step_000")
    step_index = 0
    while elapsed_s < float(args.max_time_s) - 1.0e-9:
        if overetch_stop_time_s is not None and elapsed_s >= overetch_stop_time_s - 1.0e-9:
            break
        step_index += 1
        next_target_s = elapsed_s + float(args.chunk_time_s)
        if overetch_stop_time_s is not None:
            next_target_s = min(next_target_s, overetch_stop_time_s)
        step_duration_s = min(float(args.max_time_s) - elapsed_s, next_target_s - elapsed_s)
        if step_duration_s <= 1.0e-9:
            break

        process = build_process(domain, _with_duration(case_config, step_duration_s))
        process.apply()
        elapsed_s += step_duration_s
        row = save_step(step_index, f"step_{step_index:03d}")
        if first_si_exposure_time_s is None and bool(row["first_si_exposure_detected"]):
            first_si_exposure_time_s = float(elapsed_s)
            overetch_stop_time_s = min(float(args.max_time_s), first_si_exposure_time_s * (1.0 + float(args.overetch_fraction)))

    surface_pvd = write_pvd_collection(geometry_dir / "pcm_endpoint_3d_surface_timeseries.pvd", surface_series)
    hull_pvd = write_pvd_collection(geometry_dir / "pcm_endpoint_3d_hull_timeseries.pvd", hull_series)
    volume_pvd = write_pvd_collection(geometry_dir / "pcm_endpoint_3d_volume_timeseries.pvd", volume_series) if volume_series else None
    domain_state_manifest = states_dir / "domain_state_manifest.csv"
    save_dataframe(pd.DataFrame(domain_state_rows), domain_state_manifest)

    timeline_df = pd.DataFrame(timeline_rows)
    save_dataframe(timeline_df.drop(columns=["material_surface_lengths_nm"], errors="ignore"), output_dir / "pcm_endpoint_3d_timeline.csv")
    window_timeline_df = pd.concat(window_timeline_parts, ignore_index=True) if window_timeline_parts else pd.DataFrame()
    save_dataframe(window_timeline_df, output_dir / "pcm_endpoint_3d_window_timeline.csv")

    final_row = timeline_rows[-1]
    mean_removed = float(final_row["oxide_removed_mean_nm"])
    final_process_time_s = float(final_row["process_time_s"])
    etch_rate_a_per_s = 0.0 if final_process_time_s <= 1.0e-9 else 10.0 * mean_removed / final_process_time_s
    summary = {
        "mode": "native_viennaps_2d_endpoint_extruded_to_3d",
        "case_id": str(case_meta["case_id"]),
        "case_description": str(case_meta.get("description", "")),
        "layout_id": str(args.layout_id),
        "source_process_model_name": "ps.d2.FluorocarbonEtching",
        "extrusion": {
            "length_nm": float(args.length_nm),
            "axis": "new y-axis from native 2D cross-section",
            "roughness_seeded": False,
            "true_3d_process_apply_called": False,
            "volume_export_enabled": bool(save_volume),
            "note": "Each 3D file is an extrusion of the live native 2D endpoint domain at that process time.",
        },
        "process_apply_called": bool(any(row["process_apply_called"] for row in timeline_rows)),
        "first_si_exposure_time_s": first_si_exposure_time_s,
        "overetch_stop_time_s": overetch_stop_time_s,
        "final_process_time_s": final_process_time_s,
        "final_oxide_clear_pct_mean_window": float(final_row["oxide_clear_pct_mean_window"]),
        "final_oxide_clear_pct_max_window": float(final_row["oxide_clear_pct_max_window"]),
        "final_oxide_remaining_mean_nm": float(final_row["oxide_remaining_mean_nm"]),
        "final_oxide_remaining_min_nm": float(final_row["oxide_remaining_min_nm"]),
        "final_silicon_recess_max_nm": float(final_row["silicon_recess_max_nm"]),
        "oxide_etch_rate_A_per_s_mean_window": float(etch_rate_a_per_s),
        "step_count": int(step_index),
        "geometry": stack_summary,
        "process": case_config["process"],
        "solver": case_config["solver"],
        "outputs": {
            "endpoint_3d_surface_timeseries": str(surface_pvd.resolve()),
            "endpoint_3d_hull_timeseries": str(hull_pvd.resolve()),
            "endpoint_3d_volume_timeseries": str(volume_pvd.resolve()) if volume_pvd is not None else "",
            "domain_state_2d_manifest": str(domain_state_manifest.resolve()),
            "timeline_csv": str((output_dir / "pcm_endpoint_3d_timeline.csv").resolve()),
            "window_timeline_csv": str((output_dir / "pcm_endpoint_3d_window_timeline.csv").resolve()),
            "material_id_legend": str((output_dir / "material_id_legend.yaml").resolve()),
        },
        "notes": [
            "This maintains a 3D ParaView version of the established native 2D representative_mix_low_energy endpoint result.",
            "No 3D roughness is seeded. This is a smooth extrusion along 1 um of the native 2D cross-section.",
            "This is not a true native d3.Process etch; it is a 3D artifact preservation/export path for the trusted 2D endpoint result.",
        ],
    }
    write_yaml(summary, output_dir / "pcm_endpoint_3d_extrusion_summary.yaml")
    write_text(
        "\n".join(
            [
                "mode: native_viennaps_2d_endpoint_extruded_to_3d",
                f"case_id: {summary['case_id']}",
                f"layout_id: {summary['layout_id']}",
                f"length_nm: {args.length_nm}",
                "roughness_seeded: False",
                "true_3d_process_apply_called: False",
                f"volume_export_enabled: {save_volume}",
                f"first_si_exposure_time_s: {first_si_exposure_time_s}",
                f"final_process_time_s: {summary['final_process_time_s']}",
                f"endpoint_3d_surface_timeseries: {surface_pvd.resolve()}",
                f"endpoint_3d_hull_timeseries: {hull_pvd.resolve()}",
                f"endpoint_3d_volume_timeseries: {volume_pvd.resolve() if volume_pvd is not None else ''}",
            ]
        )
        + "\n",
        output_dir / "pcm_endpoint_3d_extrusion_log.txt",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay native 2D PCM endpoint and extrude each step to a 3D ParaView slab.")
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "native_pcm_transport.yaml"))
    parser.add_argument("--case-id", type=str, default="low_energy")
    parser.add_argument("--layout-id", type=str, default="representative_mix")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "native_pcm_endpoint" / "representative_mix_low_energy_3d_extruded")
    parser.add_argument("--length-nm", type=float, default=1000.0)
    parser.add_argument("--chunk-time-s", type=float, default=12.0)
    parser.add_argument("--max-time-s", type=float, default=170.0)
    parser.add_argument("--overetch-fraction", type=float, default=0.15)
    parser.add_argument("--rays-per-point", type=int, default=80)
    parser.add_argument("--max-reflections", type=int, default=1)
    parser.add_argument("--save-volume", type=str, default="false", help="Save 3D VTU volume meshes. This is expensive for the full PCM extrusion.")
    parser.add_argument("--x-samples-per-window", type=int, default=21)
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = extrude_native_pcm_endpoint_to_3d(args)
    print(f"3D extrusion endpoint completed: {summary['case_id']} / {summary['layout_id']}")
    print(f"Summary: {Path(args.output_dir) / 'pcm_endpoint_3d_extrusion_summary.yaml'}")


if __name__ == "__main__":
    main()
