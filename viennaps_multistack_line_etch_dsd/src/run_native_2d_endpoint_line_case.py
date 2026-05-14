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
from native_endpoint_utils import write_endpoint_observables
from native_flux_utils import write_flux_mesh_outputs
from native_profile_utils import write_pvd_collection
from run_native_explicit_line_case import (
    _build_material_legend,
    _select_case_config,
    build_explicit_line_stack,
    build_process,
    viennaps_required,
)


def _with_duration(case_config: dict[str, Any], duration_s: float) -> dict[str, Any]:
    return deep_merge_dicts(case_config, {"process": {"duration_s": float(duration_s)}})


def _save_domain_meshes(domain: Any, output_dir: Path, prefix: str) -> dict[str, Path]:
    surface = output_dir / f"{prefix}_surface_interfaces.vtp"
    hull = output_dir / f"{prefix}_hull"
    volume = output_dir / f"{prefix}_volume"
    domain.saveSurfaceMesh(str(surface), True)
    domain.saveHullMesh(str(hull), 0.0)
    domain.saveVolumeMesh(str(volume))
    return {
        "surface": surface,
        "hull": hull.with_suffix(".vtp"),
        "volume": output_dir / f"{prefix}_volume_volume.vtu",
    }


def run_native_2d_endpoint_line_case(
    config_path: Path,
    output_dir: Path,
    case_id: str | None,
    chunk_time_s: float,
    max_time_s: float,
    overetch_fraction: float,
    oxide_clear_threshold_nm: float,
    x_samples_per_window: int,
    flux_every_step: bool,
) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)
    config = load_yaml(config_path)
    case_config, case_meta = _select_case_config(config, case_id)
    output_dir = ensure_directory(output_dir)

    domain, stack_summary = build_explicit_line_stack(case_config)
    material_legend = _build_material_legend(domain, case_config)

    surface_series: list[tuple[float, Path]] = []
    hull_series: list[tuple[float, Path]] = []
    volume_series: list[tuple[float, Path]] = []
    timeline_rows: list[dict[str, Any]] = []
    sample_paths: list[str] = []
    flux_outputs: list[dict[str, str | float]] = []

    elapsed_s = 0.0
    first_si_exposure_time_s: float | None = None
    overetch_stop_time_s: float | None = None

    def save_step(step_index: int, prefix: str) -> dict[str, Any]:
        mesh_paths = _save_domain_meshes(domain, output_dir, prefix)
        surface_series.append((elapsed_s, mesh_paths["surface"]))
        hull_series.append((elapsed_s, mesh_paths["hull"]))
        volume_series.append((elapsed_s, mesh_paths["volume"]))
        samples_path = output_dir / f"{prefix}_endpoint_samples.csv"
        observables = write_endpoint_observables(
            surface_mesh=domain.getSurfaceMesh(),
            geometry_cfg=case_config["geometry"],
            stack_summary=stack_summary,
            material_legend=material_legend,
            process_time_s=elapsed_s,
            output_samples_path=samples_path,
            x_samples_per_window=x_samples_per_window,
            oxide_clear_threshold_nm=oxide_clear_threshold_nm,
        )
        sample_paths.append(str(samples_path.resolve()))
        row = {
            "step_index": int(step_index),
            "prefix": prefix,
            **observables,
            "surface_vtp": str(mesh_paths["surface"].resolve()),
            "hull_vtp": str(mesh_paths["hull"].resolve()),
            "volume_vtu": str(mesh_paths["volume"].resolve()),
            "endpoint_samples_csv": str(samples_path.resolve()),
            "process_apply_called": bool(step_index > 0),
        }
        timeline_rows.append(row)
        return row

    save_step(0, "step_000")

    step_index = 0
    while elapsed_s < max_time_s - 1.0e-9:
        if overetch_stop_time_s is not None and elapsed_s >= overetch_stop_time_s - 1.0e-9:
            break

        step_index += 1
        next_target = elapsed_s + chunk_time_s
        if overetch_stop_time_s is not None:
            next_target = min(next_target, overetch_stop_time_s)
        step_duration_s = min(max_time_s - elapsed_s, next_target - elapsed_s)
        if step_duration_s <= 1.0e-9:
            break

        step_config = _with_duration(case_config, step_duration_s)
        process = build_process(domain, step_config)
        if flux_every_step:
            flux_mesh = process.calculateFlux()
            flux_result = write_flux_mesh_outputs(
                module=module,
                mesh=flux_mesh,
                output_dir=output_dir,
                prefix=f"step_{step_index:03d}_pre_apply",
                geometry_cfg=case_config["geometry"],
                stack_summary=stack_summary,
            )
            flux_outputs.append({"process_time_s": float(elapsed_s), **flux_result})

        process.apply()
        elapsed_s += step_duration_s
        row = save_step(step_index, f"step_{step_index:03d}")

        if first_si_exposure_time_s is None and float(row["oxide_clear_fraction"]) > 0.0:
            first_si_exposure_time_s = float(elapsed_s)
            overetch_stop_time_s = min(max_time_s, first_si_exposure_time_s * (1.0 + overetch_fraction))

    timeline_df = pd.DataFrame(timeline_rows)
    timeline_csv = output_dir / "endpoint_timeline.csv"
    save_dataframe(timeline_df, timeline_csv)
    if flux_outputs:
        save_dataframe(pd.DataFrame(flux_outputs), output_dir / "flux_outputs.csv")
    write_yaml({"materials": material_legend}, output_dir / "material_id_legend.yaml")

    surface_pvd = write_pvd_collection(output_dir / "endpoint_surface_timeseries.pvd", surface_series)
    hull_pvd = write_pvd_collection(output_dir / "endpoint_hull_timeseries.pvd", hull_series)
    volume_pvd = write_pvd_collection(output_dir / "endpoint_volume_timeseries.pvd", volume_series)

    final_row = timeline_rows[-1]
    summary = {
        "case_id": case_meta["case_id"],
        "case_description": case_meta["description"],
        "mode": "native_viennaps_endpoint_2d",
        "process_model_name": "ps.d2.FluorocarbonEtching",
        "process_apply_called": True,
        "endpoint_detection": "sampled exposed-field oxide remaining from native surface mesh",
        "chunk_time_s": float(chunk_time_s),
        "max_time_s": float(max_time_s),
        "overetch_fraction": float(overetch_fraction),
        "oxide_clear_threshold_nm": float(oxide_clear_threshold_nm),
        "first_si_exposure_time_s": first_si_exposure_time_s,
        "overetch_stop_time_s": overetch_stop_time_s,
        "final_process_time_s": float(final_row["process_time_s"]),
        "final_oxide_clear_pct": float(final_row["oxide_clear_pct"]),
        "final_oxide_remaining_mean_nm": float(final_row["oxide_remaining_mean_nm"]),
        "final_oxide_remaining_min_nm": float(final_row["oxide_remaining_min_nm"]),
        "final_silicon_recess_max_nm": float(final_row["silicon_recess_max_nm"]),
        "step_count": int(step_index),
        "geometry": case_config["geometry"],
        "stack_summary": stack_summary,
        "process": case_config["process"],
        "solver": case_config["solver"],
        "outputs": {
            "endpoint_timeline_csv": str(timeline_csv.resolve()),
            "endpoint_surface_timeseries": str(surface_pvd.resolve()),
            "endpoint_hull_timeseries": str(hull_pvd.resolve()),
            "endpoint_volume_timeseries": str(volume_pvd.resolve()),
            "final_surface_vtp": str(final_row["surface_vtp"]),
            "final_volume_vtu": str(final_row["volume_vtu"]),
            "material_id_legend": str((output_dir / "material_id_legend.yaml").resolve()),
            "sample_csvs": sample_paths,
        },
        "notes": [
            "This runner advances the native ViennaPS domain in chunks and does not use a precomputed endpoint time.",
            "First silicon exposure is inferred when sampled exposed-field oxide remaining is at or below the configured threshold.",
            "The primary outputs are VTK/PVD meshes and temporal CSV observables, not PNG profile drawings.",
        ],
    }
    write_yaml(summary, output_dir / "endpoint_summary.yaml")
    write_text(
        "\n".join(
            [
                f"case_id: {summary['case_id']}",
                "mode: native_viennaps_endpoint_2d",
                "process_model_name: ps.d2.FluorocarbonEtching",
                "process_apply_called: True",
                f"chunk_time_s: {chunk_time_s}",
                f"max_time_s: {max_time_s}",
                f"first_si_exposure_time_s: {first_si_exposure_time_s}",
                f"overetch_stop_time_s: {overetch_stop_time_s}",
                f"final_process_time_s: {summary['final_process_time_s']}",
                f"final_oxide_clear_pct: {summary['final_oxide_clear_pct']:.3f}",
                f"final_oxide_remaining_mean_nm: {summary['final_oxide_remaining_mean_nm']:.3f}",
                f"final_silicon_recess_max_nm: {summary['final_silicon_recess_max_nm']:.3f}",
                f"endpoint_timeline_csv: {summary['outputs']['endpoint_timeline_csv']}",
                f"endpoint_volume_timeseries: {summary['outputs']['endpoint_volume_timeseries']}",
            ]
        ),
        output_dir / "endpoint_log.txt",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run native 2D explicit line stack until endpoint detection.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "config" / "native_explicit_line_stack.yaml"),
        help="Native explicit line stack config.",
    )
    parser.add_argument("--case-id", type=str, default="baseline", help="Sensitivity case ID.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "runs" / "native_2d_endpoint_line" / "baseline"),
        help="Output directory.",
    )
    parser.add_argument("--chunk-time-s", type=float, default=6.0, help="Native Process.apply chunk duration.")
    parser.add_argument("--max-time-s", type=float, default=120.0, help="Safety maximum process time.")
    parser.add_argument("--overetch-fraction", type=float, default=0.15, help="Overetch fraction after first Si exposure.")
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0, help="Field oxide clear threshold.")
    parser.add_argument("--x-samples-per-window", type=int, default=81, help="Endpoint samples per exposed field window.")
    parser.add_argument("--flux-every-step", action="store_true", help="Also export native pre-apply flux meshes each step.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    case_id = args.case_id.strip() if args.case_id is not None else None
    if case_id == "":
        case_id = None
    summary = run_native_2d_endpoint_line_case(
        config_path=Path(args.config),
        output_dir=Path(args.output_dir),
        case_id=case_id,
        chunk_time_s=float(args.chunk_time_s),
        max_time_s=float(args.max_time_s),
        overetch_fraction=float(args.overetch_fraction),
        oxide_clear_threshold_nm=float(args.oxide_clear_threshold_nm),
        x_samples_per_window=int(args.x_samples_per_window),
        flux_every_step=bool(args.flux_every_step),
    )
    print(f"Native 2D endpoint line run completed: {summary['case_id']}")
    print(f"Endpoint timeline: {summary['outputs']['endpoint_timeline_csv']}")


if __name__ == "__main__":
    main()
