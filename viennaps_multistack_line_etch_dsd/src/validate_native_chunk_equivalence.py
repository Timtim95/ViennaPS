from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_text, write_yaml
from native_profile_utils import measure_oxide_line_profile, write_pvd_collection
from run_native_oxide_only_proof import (
    _build_material_legend,
    _select_case_config,
    build_oxide_only_stack,
    build_process,
    strip_domain_copy,
    viennaps_required,
)


METRIC_KEYS = [
    "oxide_removed_avg_nm",
    "oxide_field_remaining_nm",
    "field_surface_y_nm",
    "oxide_etch_rate_A_per_s",
    "progress_fraction",
    "line_width_bottom_nm",
    "line_width_field_floor_nm",
    "line_base_x_left_nm",
    "line_base_x_right_nm",
    "line_edge_undercut_nm",
    "sidewall_angle_deg",
    "bow_nm",
    "silicon_recess_max_nm",
]


def _with_duration(case_config: dict[str, Any], duration_s: float) -> dict[str, Any]:
    return deep_merge_dicts(case_config, {"process": {"duration_s": float(duration_s)}})


def _oxide_material_id(material_legend: list[dict[str, Any]]) -> int:
    for entry in material_legend:
        if str(entry["label"]) == "OXIDE":
            return int(entry["material_id"])
    raise ValueError("Could not find OXIDE material id in native material legend.")


def _save_domain_meshes(domain: Any, output_dir: Path, prefix: str) -> dict[str, str]:
    surface = output_dir / f"{prefix}_surface_interfaces.vtp"
    hull = output_dir / f"{prefix}_hull"
    volume = output_dir / f"{prefix}_volume"
    domain.saveSurfaceMesh(str(surface), True)
    domain.saveHullMesh(str(hull), 0.0)
    domain.saveVolumeMesh(str(volume))
    return {
        "surface": str(surface.resolve()),
        "hull": str(hull.with_suffix(".vtp").resolve()),
        "volume": str((output_dir / f"{prefix}_volume_volume.vtu").resolve()),
    }


def _measure_domain(
    domain: Any,
    case_config: dict[str, Any],
    case_id: str,
    output_dir: Path,
    profile_name: str,
) -> dict[str, Any]:
    module = viennaps_required()
    material_legend = _build_material_legend(domain, case_config)
    stripped = strip_domain_copy(domain, [module.Material.Polymer, module.Material.Mask])
    stripped_outputs = _save_domain_meshes(stripped, output_dir, f"{profile_name}_stripped")
    metrics = measure_oxide_line_profile(
        surface_mesh=stripped.getSurfaceMesh(),
        geometry_cfg=case_config["geometry"],
        stack_cfg=case_config["stack"],
        process_cfg=case_config["process"],
        provenance={
            "mode": "native_viennaps",
            "process_model_name": "ps.d2.FluorocarbonEtching",
            "process_apply_called": True,
            "run_id": case_id,
        },
        oxide_material_id=_oxide_material_id(material_legend),
        output_profile_path=output_dir / f"{profile_name}_focus_profile.csv",
        output_components_path=output_dir / f"{profile_name}_oxide_components.csv",
    )
    metrics["stripped_surface_vtp"] = stripped_outputs["surface"]
    metrics["stripped_volume_vtu"] = stripped_outputs["volume"]
    return metrics


def _run_single(case_config: dict[str, Any], case_id: str, output_dir: Path, total_time_s: float) -> dict[str, Any]:
    single_dir = ensure_directory(output_dir / "single_apply")
    run_config = _with_duration(case_config, total_time_s)
    domain, _ = build_oxide_only_stack(run_config)
    _save_domain_meshes(domain, single_dir, "initial")
    process, _ = build_process(domain, run_config)
    process.apply()
    final_outputs = _save_domain_meshes(domain, single_dir, "final")
    metrics = _measure_domain(domain, run_config, f"{case_id}_single", single_dir, "final")
    write_yaml(metrics, single_dir / "profile_metrics.yaml")
    save_dataframe(pd.DataFrame([metrics]), single_dir / "profile_metrics.csv")
    write_pvd_collection(
        single_dir / "single_surface_timeseries.pvd",
        [(0.0, single_dir / "initial_surface_interfaces.vtp"), (total_time_s, single_dir / "final_surface_interfaces.vtp")],
    )
    write_pvd_collection(
        single_dir / "single_volume_timeseries.pvd",
        [(0.0, single_dir / "initial_volume_volume.vtu"), (total_time_s, single_dir / "final_volume_volume.vtu")],
    )
    return {"metrics": metrics, "outputs": final_outputs}


def _run_chunked(
    case_config: dict[str, Any],
    case_id: str,
    output_dir: Path,
    total_time_s: float,
    chunk_time_s: float,
) -> dict[str, Any]:
    chunked_dir = ensure_directory(output_dir / "chunked_apply")
    domain, _ = build_oxide_only_stack(case_config)
    _save_domain_meshes(domain, chunked_dir, "step_000")
    surface_series: list[tuple[float, Path]] = [(0.0, chunked_dir / "step_000_surface_interfaces.vtp")]
    volume_series: list[tuple[float, Path]] = [(0.0, chunked_dir / "step_000_volume_volume.vtu")]
    elapsed_s = 0.0
    step_id = 0
    while elapsed_s < total_time_s - 1.0e-9:
        step_id += 1
        step_s = min(chunk_time_s, total_time_s - elapsed_s)
        step_config = _with_duration(case_config, step_s)
        process, _ = build_process(domain, step_config)
        process.apply()
        elapsed_s += step_s
        prefix = f"step_{step_id:03d}"
        _save_domain_meshes(domain, chunked_dir, prefix)
        surface_series.append((elapsed_s, chunked_dir / f"{prefix}_surface_interfaces.vtp"))
        volume_series.append((elapsed_s, chunked_dir / f"{prefix}_volume_volume.vtu"))

    measurement_config = _with_duration(case_config, total_time_s)
    metrics = _measure_domain(domain, measurement_config, f"{case_id}_chunked", chunked_dir, "final")
    metrics["chunk_count"] = int(step_id)
    metrics["chunk_time_s"] = float(chunk_time_s)
    write_yaml(metrics, chunked_dir / "profile_metrics.yaml")
    save_dataframe(pd.DataFrame([metrics]), chunked_dir / "profile_metrics.csv")
    write_pvd_collection(chunked_dir / "chunked_surface_timeseries.pvd", surface_series)
    write_pvd_collection(chunked_dir / "chunked_volume_timeseries.pvd", volume_series)
    return {"metrics": metrics, "chunk_count": step_id}


def _comparison_rows(single_metrics: dict[str, Any], chunked_metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in METRIC_KEYS:
        single_value = float(single_metrics.get(key, float("nan")))
        chunked_value = float(chunked_metrics.get(key, float("nan")))
        delta = chunked_value - single_value
        denominator = abs(single_value) if abs(single_value) > 1.0e-12 else float("nan")
        rows.append(
            {
                "metric": key,
                "single_apply": single_value,
                "chunked_apply": chunked_value,
                "chunk_minus_single": delta,
                "relative_delta_pct": float(100.0 * delta / denominator) if not math.isnan(denominator) else float("nan"),
            }
        )
    return rows


def validate_chunk_equivalence(
    config_path: Path,
    output_dir: Path,
    case_id: str | None,
    total_time_s: float,
    chunk_time_s: float,
) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)
    config = load_yaml(config_path)
    case_config, case_meta = _select_case_config(config, case_id)
    output_dir = ensure_directory(output_dir)

    single = _run_single(case_config, str(case_meta["case_id"]), output_dir, total_time_s)
    chunked = _run_chunked(case_config, str(case_meta["case_id"]), output_dir, total_time_s, chunk_time_s)
    comparison_df = pd.DataFrame(_comparison_rows(single["metrics"], chunked["metrics"]))
    comparison_path = output_dir / "chunk_equivalence_comparison.csv"
    save_dataframe(comparison_df, comparison_path)

    core_geometry_metrics = ["oxide_removed_avg_nm", "oxide_field_remaining_nm", "line_width_bottom_nm", "field_surface_y_nm"]
    max_abs_core_delta_nm = float(
        comparison_df.loc[
            comparison_df["metric"].isin(core_geometry_metrics),
            "chunk_minus_single",
        ]
        .abs()
        .max()
    )
    nm_metric_names = [name for name in METRIC_KEYS if name.endswith("_nm")]
    max_abs_all_nm_delta = float(
        comparison_df.loc[comparison_df["metric"].isin(nm_metric_names), "chunk_minus_single"].abs().max()
    )
    max_angle_delta_deg = float(
        comparison_df.loc[comparison_df["metric"] == "sidewall_angle_deg", "chunk_minus_single"].abs().max()
    )
    summary = {
        "case_id": case_meta["case_id"],
        "case_description": case_meta["description"],
        "mode": "native_viennaps_chunk_equivalence",
        "process_model_name": "ps.d2.FluorocarbonEtching",
        "single_apply_time_s": float(total_time_s),
        "chunk_time_s": float(chunk_time_s),
        "chunk_count": int(chunked["chunk_count"]),
        "comparison_csv": str(comparison_path.resolve()),
        "max_abs_core_geometry_delta_nm": max_abs_core_delta_nm,
        "max_abs_all_nm_metric_delta_nm": max_abs_all_nm_delta,
        "sidewall_angle_delta_deg": max_angle_delta_deg,
        "single_outputs": single["outputs"],
        "single_metrics": single["metrics"],
        "chunked_metrics": chunked["metrics"],
        "notes": [
            "This test compares one native Process.apply() call against repeated shorter native Process.apply() calls on the same Domain.",
            "Large differences are evidence that chunked endpoint simulation may reset or alter hidden coverage/polymer/process state.",
        ],
    }
    write_yaml(summary, output_dir / "chunk_equivalence_summary.yaml")
    write_text(
        "\n".join(
            [
                f"case_id: {summary['case_id']}",
                "mode: native_viennaps_chunk_equivalence",
                f"single_apply_time_s: {total_time_s}",
                f"chunk_time_s: {chunk_time_s}",
                f"chunk_count: {summary['chunk_count']}",
                f"max_abs_core_geometry_delta_nm: {max_abs_core_delta_nm:.6f}",
                f"max_abs_all_nm_metric_delta_nm: {max_abs_all_nm_delta:.6f}",
                f"sidewall_angle_delta_deg: {max_angle_delta_deg:.6f}",
                f"comparison_csv: {summary['comparison_csv']}",
            ]
        ),
        output_dir / "chunk_equivalence_log.txt",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate native ViennaPS single-vs-chunked Process.apply equivalence.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "config" / "native_oxide_only_proof.yaml"),
        help="Native oxide-only config path.",
    )
    parser.add_argument("--case-id", type=str, default="baseline", help="Sensitivity case ID.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "runs" / "native_chunk_equivalence" / "baseline"),
        help="Output directory.",
    )
    parser.add_argument("--total-time-s", type=float, default=24.0, help="Total native process duration.")
    parser.add_argument("--chunk-time-s", type=float, default=6.0, help="Chunk duration for repeated Process.apply calls.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    case_id = args.case_id.strip() if args.case_id is not None else None
    if case_id == "":
        case_id = None
    summary = validate_chunk_equivalence(
        config_path=Path(args.config),
        output_dir=Path(args.output_dir),
        case_id=case_id,
        total_time_s=float(args.total_time_s),
        chunk_time_s=float(args.chunk_time_s),
    )
    print(f"Native chunk equivalence completed: {summary['case_id']}")
    print(f"Comparison: {summary['comparison_csv']}")


if __name__ == "__main__":
    main()
