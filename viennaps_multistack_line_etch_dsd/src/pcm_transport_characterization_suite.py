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
from native_flux_utils import flux_mesh_dataframe, write_flux_mesh_outputs
from native_pcm_utils import (
    build_pcm_line_stack,
    classify_pcm_flux_samples,
    load_pcm_config,
    material_lengths_by_label,
    pcm_transport_scores,
    pcm_window_observables,
    save_pcm_domain_meshes,
    select_pcm_case_config,
    summarize_pcm_flux,
)
from native_profile_utils import write_pvd_collection
from run_native_explicit_line_case import _build_material_legend, build_process, viennaps_required


def _override_runtime(
    case_config: dict[str, Any],
    duration_s: float,
    rays_per_point: int | None,
    max_reflections: int | None,
) -> dict[str, Any]:
    overrides: dict[str, Any] = {"process": {"duration_s": float(duration_s)}}
    solver_overrides: dict[str, Any] = {}
    if rays_per_point is not None:
        solver_overrides["rays_per_point"] = int(rays_per_point)
    if max_reflections is not None:
        solver_overrides["max_reflections"] = int(max_reflections)
    if solver_overrides:
        overrides["solver"] = solver_overrides
    return deep_merge_dicts(case_config, overrides)


def _calculate_and_write_flux(
    module: Any,
    domain: Any,
    case_config: dict[str, Any],
    stack_summary: dict[str, Any],
    output_dir: Path,
    prefix: str,
) -> dict[str, Any]:
    process = build_process(domain, case_config)
    flux_mesh = process.calculateFlux()
    if flux_mesh is None:
        raise RuntimeError(f"Process.calculateFlux() returned None for `{prefix}`.")
    raw_outputs = write_flux_mesh_outputs(
        module=module,
        mesh=flux_mesh,
        output_dir=output_dir,
        prefix=prefix,
        geometry_cfg=case_config["geometry"],
        stack_summary=stack_summary,
    )
    raw_samples = flux_mesh_dataframe(flux_mesh, case_config["geometry"], stack_summary)
    classified = classify_pcm_flux_samples(raw_samples, case_config, stack_summary)
    classified_path = output_dir / f"{prefix}_pcm_flux_samples.csv"
    summary_path = output_dir / f"{prefix}_pcm_flux_summary.csv"
    save_dataframe(classified, classified_path)
    save_dataframe(summarize_pcm_flux(classified), summary_path)
    return {
        **raw_outputs,
        "pcm_flux_samples_csv": str(classified_path.resolve()),
        "pcm_flux_summary_csv": str(summary_path.resolve()),
    }


def run_pcm_transport_characterization(
    config_path: Path,
    output_dir: Path,
    case_id: str | None,
    layout_id: str | None,
    duration_s: float,
    rays_per_point: int | None,
    max_reflections: int | None,
    x_samples_per_window: int,
    oxide_clear_threshold_nm: float,
) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)
    config = load_pcm_config(config_path)
    case_config, case_meta = select_pcm_case_config(config, case_id)
    case_config = _override_runtime(case_config, duration_s, rays_per_point, max_reflections)
    output_dir = ensure_directory(output_dir)
    geometry_dir = ensure_directory(output_dir / "geometry_outputs")
    transport_dir = ensure_directory(output_dir / "transport_outputs")
    metrics_dir = ensure_directory(output_dir / "metric_extractors")

    domain, stack_summary, case_config = build_pcm_line_stack(case_config, layout_id=layout_id)
    material_legend = _build_material_legend(domain, case_config)
    write_yaml({"materials": material_legend}, output_dir / "material_id_legend.yaml")

    initial_meshes = save_pcm_domain_meshes(domain, geometry_dir, "initial")
    pre_flux = _calculate_and_write_flux(
        module=module,
        domain=domain,
        case_config=case_config,
        stack_summary=stack_summary,
        output_dir=transport_dir / "pre_apply",
        prefix="pre_apply",
    )

    process = build_process(domain, case_config)
    process.apply()

    final_meshes = save_pcm_domain_meshes(domain, geometry_dir, "final")
    post_flux = _calculate_and_write_flux(
        module=module,
        domain=domain,
        case_config=case_config,
        stack_summary=stack_summary,
        output_dir=transport_dir / "post_apply",
        prefix="post_apply",
    )

    final_surface_mesh = domain.getSurfaceMesh()
    samples_path = metrics_dir / "pcm_endpoint_samples.csv"
    window_df = pcm_window_observables(
        surface_mesh=final_surface_mesh,
        case_config=case_config,
        stack_summary=stack_summary,
        material_legend=material_legend,
        process_time_s=duration_s,
        output_samples_path=samples_path,
        x_samples_per_window=x_samples_per_window,
        oxide_clear_threshold_nm=oxide_clear_threshold_nm,
    )
    window_csv = metrics_dir / "pcm_window_observables.csv"
    save_dataframe(window_df, window_csv)

    post_flux_summary = pd.read_csv(post_flux["pcm_flux_summary_csv"])
    scores = pcm_transport_scores(post_flux_summary, window_df)
    material_lengths = material_lengths_by_label(final_surface_mesh, material_legend)

    surface_pvd = write_pvd_collection(
        geometry_dir / "pcm_surface_timeseries.pvd",
        [(0.0, initial_meshes["surface_vtp"]), (float(duration_s), final_meshes["surface_vtp"])],
    )
    hull_pvd = write_pvd_collection(
        geometry_dir / "pcm_hull_timeseries.pvd",
        [(0.0, initial_meshes["hull_vtp"]), (float(duration_s), final_meshes["hull_vtp"])],
    )
    volume_pvd = write_pvd_collection(
        geometry_dir / "pcm_volume_timeseries.pvd",
        [(0.0, initial_meshes["volume_vtu"]), (float(duration_s), final_meshes["volume_vtu"])],
    )

    mean_removed = float(window_df["oxide_removed_mean_nm"].mean()) if not window_df.empty else 0.0
    etch_rate_a_per_s = 10.0 * mean_removed / max(float(duration_s), 1.0e-9)
    silicon_recess_max = float(window_df["silicon_recess_max_nm"].max()) if not window_df.empty else 0.0
    oxide_clear_pct_mean = float(window_df["oxide_clear_pct"].mean()) if not window_df.empty else 0.0

    summary = {
        "mode": "native_viennaps_pcm_transport",
        "case_id": case_meta["case_id"],
        "case_description": case_meta["description"],
        "layout_id": stack_summary["layout_id"],
        "process_model_name": "ps.d2.FluorocarbonEtching",
        "process_apply_called": True,
        "calculate_flux_called": True,
        "duration_s": float(duration_s),
        "oxide_etch_rate_A_per_s_mean_window": float(etch_rate_a_per_s),
        "oxide_clear_pct_mean_window": oxide_clear_pct_mean,
        "silicon_recess_max_nm": silicon_recess_max,
        "transport_scores": scores,
        "material_surface_lengths_nm": material_lengths,
        "geometry": case_config["geometry"],
        "stack_summary": stack_summary,
        "process": case_config["process"],
        "solver": case_config["solver"],
        "outputs": {
            "geometry_outputs_dir": str(geometry_dir.resolve()),
            "transport_outputs_dir": str(transport_dir.resolve()),
            "metric_extractors_dir": str(metrics_dir.resolve()),
            "surface_timeseries_pvd": str(surface_pvd.resolve()),
            "hull_timeseries_pvd": str(hull_pvd.resolve()),
            "volume_timeseries_pvd": str(volume_pvd.resolve()),
            "final_surface_vtp": str(final_meshes["surface_vtp"].resolve()),
            "final_volume_vtu": str(final_meshes["volume_vtu"].resolve()),
            "pre_flux_mesh_vtp": pre_flux["flux_mesh_vtp"],
            "post_flux_mesh_vtp": post_flux["flux_mesh_vtp"],
            "post_pcm_flux_samples_csv": post_flux["pcm_flux_samples_csv"],
            "post_pcm_flux_summary_csv": post_flux["pcm_flux_summary_csv"],
            "pcm_window_observables_csv": str(window_csv.resolve()),
            "pcm_endpoint_samples_csv": str(samples_path.resolve()),
        },
        "warnings": [
            "Flux values are native operational observables, not verified physical-unit fluxes.",
            "This PCM run does not add ARDE, charging, taper, bow, or loading correction terms.",
        ],
    }
    write_yaml(summary, output_dir / "pcm_case_summary.yaml")
    write_text(
        "\n".join(
            [
                "mode: native_viennaps_pcm_transport",
                f"case_id: {summary['case_id']}",
                f"layout_id: {summary['layout_id']}",
                "process_apply_called: True",
                "calculate_flux_called: True",
                f"duration_s: {duration_s}",
                f"oxide_etch_rate_A_per_s_mean_window: {etch_rate_a_per_s:.6g}",
                f"silicon_recess_max_nm: {silicon_recess_max:.6g}",
                f"confidence_score: {scores['confidence_score']:.6g}",
                f"signal_score: {scores['signal_score']:.6g}",
                f"surface_timeseries_pvd: {surface_pvd.resolve()}",
                f"post_flux_mesh_vtp: {post_flux['flux_mesh_vtp']}",
            ]
        ),
        output_dir / "pcm_case_log.txt",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a native ViennaPS 2D PCM transport characterization case.")
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "native_pcm_transport.yaml"))
    parser.add_argument("--case-id", type=str, default="baseline")
    parser.add_argument("--layout-id", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "results" / "pcm_transport" / "baseline"))
    parser.add_argument("--duration-s", type=float, default=24.0)
    parser.add_argument("--rays-per-point", type=int, default=None)
    parser.add_argument("--max-reflections", type=int, default=None)
    parser.add_argument("--x-samples-per-window", type=int, default=31)
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    case_id = args.case_id.strip() if args.case_id else None
    layout_id = args.layout_id.strip() if args.layout_id else None
    summary = run_pcm_transport_characterization(
        config_path=Path(args.config),
        output_dir=Path(args.output_dir),
        case_id=case_id,
        layout_id=layout_id,
        duration_s=float(args.duration_s),
        rays_per_point=args.rays_per_point,
        max_reflections=args.max_reflections,
        x_samples_per_window=int(args.x_samples_per_window),
        oxide_clear_threshold_nm=float(args.oxide_clear_threshold_nm),
    )
    print(f"PCM native transport case completed: {summary['case_id']} / {summary['layout_id']}")
    print(f"Summary: {Path(args.output_dir) / 'pcm_case_summary.yaml'}")


if __name__ == "__main__":
    main()
