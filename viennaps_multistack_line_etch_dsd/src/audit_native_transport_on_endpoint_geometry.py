from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit_native_transport_semantics import AUDIT_FIELDS, _aggregate_case
from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_text, write_yaml
from native_endpoint_utils import endpoint_observables
from native_flux_utils import flux_mesh_dataframe, mesh_data_inventory, write_flux_mesh_outputs
from native_profile_utils import write_pvd_collection
from run_native_explicit_line_case import (
    _build_material_legend,
    _select_case_config,
    build_explicit_line_stack,
    build_process,
    viennaps_required,
)


def _depth_sweep_cases() -> list[dict[str, Any]]:
    return [
        {"case_id": "baseline", "knob": "baseline", "knob_value": 1.0, "overrides": {}},
        {"case_id": "reflections_0", "knob": "maxReflections", "knob_value": 0.0, "overrides": {"solver": {"max_reflections": 0}}},
        {"case_id": "reflections_1", "knob": "maxReflections", "knob_value": 1.0, "overrides": {"solver": {"max_reflections": 1}}},
        {"case_id": "reflections_4", "knob": "maxReflections", "knob_value": 4.0, "overrides": {"solver": {"max_reflections": 4}}},
        {"case_id": "reflections_8", "knob": "maxReflections", "knob_value": 8.0, "overrides": {"solver": {"max_reflections": 8}}},
        {"case_id": "rays_100", "knob": "raysPerPoint", "knob_value": 100.0, "overrides": {"solver": {"rays_per_point": 100}}},
        {"case_id": "rays_1000", "knob": "raysPerPoint", "knob_value": 1000.0, "overrides": {"solver": {"rays_per_point": 1000}}},
        {"case_id": "ionExponent_30", "knob": "ionExponent", "knob_value": 30.0, "overrides": {"process": {"ionExponent": 30.0}}},
        {"case_id": "ionExponent_300", "knob": "ionExponent", "knob_value": 300.0, "overrides": {"process": {"ionExponent": 300.0}}},
        {"case_id": "passivation_low", "knob": "passivationFlux", "knob_value": 1.4, "overrides": {"process": {"passivationFlux": 1.4}}},
        {"case_id": "passivation_high", "knob": "passivationFlux", "knob_value": 5.6, "overrides": {"process": {"passivationFlux": 5.6}}},
    ]


def _with_duration(case_config: dict[str, Any], duration_s: float) -> dict[str, Any]:
    return deep_merge_dicts(case_config, {"process": {"duration_s": float(duration_s)}})


def _advance_domain_to_time(
    domain: Any,
    case_config: dict[str, Any],
    target_time_s: float,
    chunk_time_s: float,
) -> None:
    elapsed_s = 0.0
    while elapsed_s < target_time_s - 1.0e-9:
        step_s = min(float(chunk_time_s), float(target_time_s) - elapsed_s)
        step_config = _with_duration(case_config, step_s)
        process = build_process(domain, step_config)
        process.apply()
        elapsed_s += step_s


def _copy_domain(domain: Any) -> Any:
    module = viennaps_required()
    copied = module.Domain()
    copied.deepCopy(domain)
    return copied


def _save_depth_geometry(domain: Any, output_dir: Path, depth_time_s: float) -> dict[str, str]:
    prefix = f"depth_{depth_time_s:g}s".replace(".", "p")
    surface = output_dir / f"{prefix}_surface_interfaces.vtp"
    hull = output_dir / f"{prefix}_hull"
    volume = output_dir / f"{prefix}_volume"
    domain.saveSurfaceMesh(str(surface), True)
    domain.saveHullMesh(str(hull), 0.0)
    domain.saveVolumeMesh(str(volume))
    return {
        "surface_vtp": str(surface.resolve()),
        "hull_vtp": str(hull.with_suffix(".vtp").resolve()),
        "volume_vtu": str((output_dir / f"{prefix}_volume_volume.vtu").resolve()),
    }


def _response_ratios(aggregate_df: pd.DataFrame) -> pd.DataFrame:
    baseline = aggregate_df.loc[
        aggregate_df["case_id"] == "baseline",
        ["depth_time_s", "field", "mean_all", "bottom_to_sidewall_ratio", "open_field_to_protected_ratio"],
    ].rename(
        columns={
            "mean_all": "baseline_mean_all",
            "bottom_to_sidewall_ratio": "baseline_bottom_to_sidewall_ratio",
            "open_field_to_protected_ratio": "baseline_open_field_to_protected_ratio",
        }
    )
    result = aggregate_df.merge(baseline, on=["depth_time_s", "field"], how="left")
    result["mean_all_ratio_to_depth_baseline"] = result["mean_all"] / result["baseline_mean_all"].replace(0.0, pd.NA)
    result["bottom_to_sidewall_delta_vs_depth_baseline"] = (
        result["bottom_to_sidewall_ratio"] - result["baseline_bottom_to_sidewall_ratio"]
    )
    result["open_field_to_protected_delta_vs_depth_baseline"] = (
        result["open_field_to_protected_ratio"] - result["baseline_open_field_to_protected_ratio"]
    )
    return result


def audit_transport_on_endpoint_geometry(
    config_path: Path,
    semantics_path: Path,
    output_dir: Path,
    base_case_id: str | None,
    depth_times_s: list[float],
    chunk_time_s: float,
    x_samples_per_window: int,
    oxide_clear_threshold_nm: float,
) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)
    config = load_yaml(config_path)
    semantics = load_yaml(semantics_path)
    base_config, base_meta = _select_case_config(config, base_case_id)
    output_dir = ensure_directory(output_dir)
    geometry_dir = ensure_directory(output_dir / "geometry_outputs")
    transport_dir = ensure_directory(output_dir / "transport_outputs")

    aggregate_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    depth_observable_rows: list[dict[str, Any]] = []
    geometry_rows: list[dict[str, Any]] = []

    sorted_depths = sorted(float(depth) for depth in depth_times_s)
    for depth_time_s in sorted_depths:
        depth_label = f"{depth_time_s:g}s".replace(".", "p")
        depth_dir = ensure_directory(transport_dir / f"depth_{depth_label}")
        domain, stack_summary = build_explicit_line_stack(base_config)
        if depth_time_s > 0.0:
            _advance_domain_to_time(domain, base_config, target_time_s=depth_time_s, chunk_time_s=chunk_time_s)

        material_legend = _build_material_legend(domain, base_config)
        geometry_outputs = _save_depth_geometry(domain, geometry_dir, depth_time_s)
        depth_observables = endpoint_observables(
            surface_mesh=domain.getSurfaceMesh(),
            geometry_cfg=base_config["geometry"],
            stack_summary=stack_summary,
            material_legend=material_legend,
            process_time_s=depth_time_s,
            x_samples_per_window=x_samples_per_window,
            oxide_clear_threshold_nm=oxide_clear_threshold_nm,
        )["summary"]
        depth_observable_rows.append({"depth_time_s": depth_time_s, **depth_observables})
        geometry_rows.append({"depth_time_s": depth_time_s, **geometry_outputs})

        pvd_entries: list[tuple[float, Path]] = []
        for case_index, case_def in enumerate(_depth_sweep_cases()):
            case_id = str(case_def["case_id"])
            case_dir = ensure_directory(depth_dir / case_id)
            case_config = deep_merge_dicts(base_config, case_def["overrides"])
            flux_domain = _copy_domain(domain)
            process = build_process(flux_domain, case_config)
            flux_mesh = process.calculateFlux()
            if flux_mesh is None:
                raise RuntimeError(f"process.calculateFlux() returned None for depth {depth_time_s}s case {case_id}.")

            outputs = write_flux_mesh_outputs(
                module=module,
                mesh=flux_mesh,
                output_dir=case_dir,
                prefix=f"depth_{depth_label}_{case_id}",
                geometry_cfg=case_config["geometry"],
                stack_summary=stack_summary,
            )
            pvd_entries.append((float(case_index), Path(outputs["flux_mesh_vtp"])))
            samples_df = flux_mesh_dataframe(flux_mesh, case_config["geometry"], stack_summary)
            summary_df = pd.read_csv(outputs["flux_summary_csv"])
            inventory = mesh_data_inventory(flux_mesh)

            for row in _aggregate_case(
                case_id=case_id,
                knob=str(case_def["knob"]),
                value=float(case_def["knob_value"]),
                samples_df=samples_df,
                summary_df=summary_df,
            ):
                row["depth_time_s"] = float(depth_time_s)
                aggregate_rows.append(row)

            case_rows.append(
                {
                    "depth_time_s": float(depth_time_s),
                    "case_id": case_id,
                    "knob": str(case_def["knob"]),
                    "knob_value": float(case_def["knob_value"]),
                    "ionFlux": float(case_config["process"]["ionFlux"]),
                    "etchantFlux": float(case_config["process"]["etchantFlux"]),
                    "passivationFlux": float(case_config["process"]["passivationFlux"]),
                    "meanEnergy_eV": float(case_config["process"]["meanEnergy_eV"]),
                    "sigmaEnergy_eV": float(case_config["process"]["sigmaEnergy_eV"]),
                    "ionExponent": float(case_config["process"]["ionExponent"]),
                    "rays_per_point": int(case_config["solver"].get("rays_per_point", 0)),
                    "max_reflections": int(case_config["solver"].get("max_reflections", -1)),
                    "scalar_labels": ", ".join(inventory["scalar_labels"]),
                    "vector_labels": ", ".join(inventory["vector_labels"]),
                    **outputs,
                }
            )

        write_pvd_collection(depth_dir / f"depth_{depth_label}_flux_meshes.pvd", pvd_entries)

    aggregate_df = pd.DataFrame(aggregate_rows)
    case_df = pd.DataFrame(case_rows)
    depth_df = pd.DataFrame(depth_observable_rows)
    geometry_df = pd.DataFrame(geometry_rows)
    response_df = _response_ratios(aggregate_df)

    aggregate_csv = output_dir / "endpoint_transport_audit.csv"
    response_csv = output_dir / "endpoint_transport_response_ratios.csv"
    cases_csv = output_dir / "endpoint_transport_cases.csv"
    depth_csv = output_dir / "endpoint_depth_observables.csv"
    geometry_csv = output_dir / "endpoint_geometry_outputs.csv"
    save_dataframe(aggregate_df, aggregate_csv)
    save_dataframe(response_df, response_csv)
    save_dataframe(case_df, cases_csv)
    save_dataframe(depth_df, depth_csv)
    save_dataframe(geometry_df, geometry_csv)

    summary = {
        "transport_semantics_version": semantics.get("transport_semantics_version", 0.1),
        "mode": "native_viennaps_transport_on_endpoint_geometry",
        "base_case_id": base_meta["case_id"],
        "base_case_description": base_meta["description"],
        "source": "native Process.calculateFlux() on native geometries advanced by Process.apply()",
        "depth_times_s": sorted_depths,
        "chunk_time_s": float(chunk_time_s),
        "sweep_case_count_per_depth": len(_depth_sweep_cases()),
        "audit_fields": AUDIT_FIELDS,
        "outputs": {
            "endpoint_transport_audit_csv": str(aggregate_csv.resolve()),
            "endpoint_transport_response_ratios_csv": str(response_csv.resolve()),
            "endpoint_transport_cases_csv": str(cases_csv.resolve()),
            "endpoint_depth_observables_csv": str(depth_csv.resolve()),
            "endpoint_geometry_outputs_csv": str(geometry_csv.resolve()),
        },
        "warnings": [
            "Flux fields are still operational native observables, not verified physical-unit fluxes.",
            "This audit is intended to characterize native transport behavior before any ARDE or charging correction layer is added.",
        ],
    }
    write_yaml(summary, output_dir / "endpoint_transport_audit_summary.yaml")
    write_text(
        "\n".join(
            [
                "mode: native_viennaps_transport_on_endpoint_geometry",
                f"base_case_id: {base_meta['case_id']}",
                f"depth_times_s: {sorted_depths}",
                f"sweep_case_count_per_depth: {len(_depth_sweep_cases())}",
                f"endpoint_transport_audit_csv: {aggregate_csv.resolve()}",
                f"endpoint_transport_response_ratios_csv: {response_csv.resolve()}",
                f"endpoint_depth_observables_csv: {depth_csv.resolve()}",
            ]
        ),
        output_dir / "endpoint_transport_audit_log.txt",
    )
    return summary


def _parse_depths(value: str) -> list[float]:
    depths = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not depths:
        raise ValueError("--depth-times-s must contain at least one numeric depth time.")
    return depths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit native transport on partially etched endpoint geometries.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "config" / "native_explicit_line_stack.yaml"),
        help="Native explicit line stack config.",
    )
    parser.add_argument(
        "--semantics",
        type=str,
        default=str(ROOT / "config" / "transport_semantics.yaml"),
        help="Transport semantics metadata YAML.",
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default="endpoint_prior_rate",
        help="Base native explicit line case ID.",
    )
    parser.add_argument(
        "--depth-times-s",
        type=str,
        default="60,72,78,84",
        help="Comma-separated native process times at which transport will be audited.",
    )
    parser.add_argument(
        "--chunk-time-s",
        type=float,
        default=6.0,
        help="Chunk size used to advance geometry to each depth.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "results" / "transport_audits" / "native_endpoint_transport"),
        help="Output directory.",
    )
    parser.add_argument("--x-samples-per-window", type=int, default=41, help="Endpoint observability samples per field window.")
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0, help="Field oxide clear threshold.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    case_id = args.case_id.strip() if args.case_id is not None else None
    if case_id == "":
        case_id = None
    summary = audit_transport_on_endpoint_geometry(
        config_path=Path(args.config),
        semantics_path=Path(args.semantics),
        output_dir=Path(args.output_dir),
        base_case_id=case_id,
        depth_times_s=_parse_depths(args.depth_times_s),
        chunk_time_s=float(args.chunk_time_s),
        x_samples_per_window=int(args.x_samples_per_window),
        oxide_clear_threshold_nm=float(args.oxide_clear_threshold_nm),
    )
    print("Native endpoint-geometry transport audit completed.")
    print(summary["outputs"]["endpoint_transport_audit_csv"])


if __name__ == "__main__":
    main()
