from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_text, write_yaml
from native_flux_utils import mesh_data_inventory, summarize_flux_dataframe
from native_pcm_utils import load_pcm_config, select_pcm_case_config
from native_profile_utils import write_pvd_collection
from native_runtime import apply_process_flux_engine, configure_viennaps_runtime, runtime_metadata
from run_native_explicit_line_case import _build_material_legend, build_fluorocarbon_parameters, viennaps_required


STRIPPED_MATERIAL_LABELS = ["SOC", "SIARC", "Polymer"]


def _material_id_by_label(material_legend: list[dict[str, Any]]) -> dict[str, int]:
    return {str(entry["label"]): int(entry["material_id"]) for entry in material_legend}


def _plane_level_set_3d(
    module: Any,
    bounds: list[float],
    boundary_conditions: list[Any],
    grid_delta_nm: float,
    z_nm: float,
) -> Any:
    level_set = module.ls.Domain(bounds, boundary_conditions, grid_delta_nm)
    module.ls.MakeGeometry(level_set, module.ls.Plane([0.0, 0.0, float(z_nm)], [0.0, 0.0, 1.0])).apply()
    return level_set


def _box_level_set_3d(
    module: Any,
    bounds: list[float],
    boundary_conditions: list[Any],
    grid_delta_nm: float,
    x_min_nm: float,
    y_min_nm: float,
    z_min_nm: float,
    x_max_nm: float,
    y_max_nm: float,
    z_max_nm: float,
) -> Any:
    level_set = module.ls.Domain(bounds, boundary_conditions, grid_delta_nm)
    module.ls.MakeGeometry(
        level_set,
        module.ls.Box(
            [float(x_min_nm), float(y_min_nm), float(z_min_nm)],
            [float(x_max_nm), float(y_max_nm), float(z_max_nm)],
        ),
    ).apply()
    return level_set


def _correlated_edge_offsets(
    *,
    y_edges_nm: np.ndarray,
    rms_nm: float,
    corr_nm: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    segment_count = int(len(y_edges_nm) - 1)
    if segment_count <= 0 or float(rms_nm) <= 0.0:
        return np.zeros(segment_count), np.zeros(segment_count)

    rng = np.random.default_rng(int(seed))
    dy_nm = float(np.mean(np.diff(y_edges_nm)))
    sigma_segments = max(1.0, float(corr_nm) / max(dy_nm, 1.0e-9))
    radius = int(max(3, math.ceil(4.0 * sigma_segments)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma_segments) ** 2)
    kernel /= kernel.sum()

    def make_trace() -> np.ndarray:
        raw = rng.normal(0.0, 1.0, segment_count)
        padded = np.pad(raw, (radius, radius), mode="reflect")
        smooth = np.convolve(padded, kernel, mode="valid")
        smooth -= float(np.mean(smooth))
        std = float(np.std(smooth))
        if std > 1.0e-12:
            smooth *= float(rms_nm) / std
        return smooth

    return make_trace(), make_trace()


def _rough_line_level_set(
    *,
    module: Any,
    bounds: list[float],
    boundary_conditions: list[Any],
    grid_delta_nm: float,
    y_edges_nm: np.ndarray,
    left_edges_nm: np.ndarray,
    right_edges_nm: np.ndarray,
    z_min_nm: float,
    z_max_nm: float,
) -> Any:
    if len(left_edges_nm) != len(right_edges_nm) or len(left_edges_nm) != len(y_edges_nm) - 1:
        raise ValueError("Rough line edge arrays must match the number of y segments.")

    overlap_nm = max(0.5 * float(grid_delta_nm), 1.0)
    union_level_set = None
    for idx in range(len(left_edges_nm)):
        y_min = float(y_edges_nm[idx] - overlap_nm)
        y_max = float(y_edges_nm[idx + 1] + overlap_nm)
        y_min = max(float(bounds[2]), y_min)
        y_max = min(float(bounds[3]), y_max)
        segment = _box_level_set_3d(
            module,
            bounds,
            boundary_conditions,
            grid_delta_nm,
            float(left_edges_nm[idx]),
            y_min,
            float(z_min_nm),
            float(right_edges_nm[idx]),
            y_max,
            float(z_max_nm),
        )
        if union_level_set is None:
            union_level_set = segment
        else:
            module.ls.BooleanOperation(union_level_set, segment, module.ls.BooleanOperationEnum.UNION).apply()

    if union_level_set is None:
        raise ValueError("No line segments were generated for the rough 3D line.")
    return union_level_set


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Unsupported boolean value: {value}")


def _save_domain_meshes(domain: Any, output_dir: Path, prefix: str, *, save_volume: bool) -> dict[str, Path | None]:
    output = ensure_directory(output_dir)
    surface = output / f"{prefix}_surface_interfaces.vtp"
    hull = output / f"{prefix}_hull"
    domain.saveSurfaceMesh(str(surface), True)
    domain.saveHullMesh(str(hull), 0.0)
    volume_vtu: Path | None = None
    if save_volume:
        volume = output / f"{prefix}_volume"
        domain.saveVolumeMesh(str(volume))
        volume_vtu = output / f"{prefix}_volume_volume.vtu"
    return {
        "surface_vtp": surface,
        "hull_vtp": hull.with_suffix(".vtp"),
        "volume_vtu": volume_vtu,
    }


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


def _build_process_3d(domain: Any, case_config: dict[str, Any]) -> Any:
    module = viennaps_required()
    solver_cfg = case_config["solver"]
    process_cfg = case_config["process"]
    configure_viennaps_runtime(module, solver_cfg)
    model = module.d3.FluorocarbonEtching(build_fluorocarbon_parameters(case_config))

    coverage = module.CoverageParameters()
    coverage.maxIterations = int(solver_cfg.get("coverage_max_iterations", 10))
    coverage.tolerance = float(solver_cfg.get("coverage_tolerance", 1.0e-4))

    ray = module.RayTracingParameters()
    ray.raysPerPoint = int(solver_cfg.get("rays_per_point", 80))
    if "max_reflections" in solver_cfg:
        ray.maxReflections = int(solver_cfg["max_reflections"])
    if "max_boundary_hits" in solver_cfg:
        ray.maxBoundaryHits = int(solver_cfg["max_boundary_hits"])

    advection = module.AdvectionParameters()
    advection.spatialScheme = module.util.convertSpatialScheme(str(solver_cfg["spatial_scheme"]))
    advection.temporalScheme = module.util.convertTemporalScheme(str(solver_cfg["temporal_scheme"]))
    advection.calculateIntermediateVelocities = bool(solver_cfg.get("calculate_intermediate_velocities", True))
    advection.velocityOutput = bool(solver_cfg.get("velocity_output", False))

    process = module.d3.Process()
    process.setDomain(domain)
    process.setProcessModel(model)
    process.setProcessDuration(float(process_cfg["duration_s"]))
    process.setParameters(coverage)
    process.setParameters(ray)
    process.setParameters(advection)
    apply_process_flux_engine(process, module, solver_cfg)
    return process


def build_rough_3d_line_stack(
    *,
    case_config: dict[str, Any],
    line_width_nm: float,
    length_nm: float,
    domain_width_nm: float,
    grid_delta_nm: float,
    edge_rms_nm: float,
    edge_corr_nm: float,
    edge_segment_nm: float,
    roughness_seed: int,
) -> tuple[Any, dict[str, Any], dict[str, Any], pd.DataFrame]:
    module = viennaps_required()
    module.setDimension(3)
    module.Length.setUnit(str(case_config.get("units", {}).get("length", "nm")))
    module.Time.setUnit(str(case_config.get("units", {}).get("time", "s")))

    stack_cfg = case_config["stack"]
    substrate_top_nm = float(stack_cfg["silicon_buffer_nm"])
    oxide_top_nm = substrate_top_nm + float(stack_cfg["oxide_nm"])
    soc_top_nm = oxide_top_nm + float(stack_cfg["soc_nm"])
    siarc_top_nm = soc_top_nm + float(stack_cfg["siarc_nm"])

    half_width = 0.5 * float(domain_width_nm)
    half_length = 0.5 * float(length_nm)
    bounds = [-half_width, half_width, -half_length, half_length, -1.0, siarc_top_nm + 20.0]
    boundary_conditions = [
        module.BoundaryType.REFLECTIVE_BOUNDARY,
        module.BoundaryType.REFLECTIVE_BOUNDARY,
        module.BoundaryType.INFINITE_BOUNDARY,
    ]

    domain = module.d3.Domain(bounds=bounds, boundaryConditions=boundary_conditions, gridDelta=float(grid_delta_nm))
    domain.insertNextLevelSetAsMaterial(
        _plane_level_set_3d(module, bounds, boundary_conditions, grid_delta_nm, substrate_top_nm),
        module.Material.Si,
        wrapLowerLevelSet=True,
    )
    domain.insertNextLevelSetAsMaterial(
        _plane_level_set_3d(module, bounds, boundary_conditions, grid_delta_nm, oxide_top_nm),
        module.Material.SiO2,
    )

    segment_count = max(1, int(math.ceil(float(length_nm) / max(float(edge_segment_nm), 1.0e-9))))
    y_edges = np.linspace(-half_length, half_length, segment_count + 1)
    left_offsets, right_offsets = _correlated_edge_offsets(
        y_edges_nm=y_edges,
        rms_nm=float(edge_rms_nm),
        corr_nm=float(edge_corr_nm),
        seed=int(roughness_seed),
    )
    nominal_left = -0.5 * float(line_width_nm)
    nominal_right = 0.5 * float(line_width_nm)
    left_edges = nominal_left + left_offsets
    right_edges = nominal_right + right_offsets

    min_line_width_nm = max(0.5 * float(line_width_nm), 4.0 * float(grid_delta_nm))
    widths = right_edges - left_edges
    too_narrow = widths < min_line_width_nm
    if np.any(too_narrow):
        centers = 0.5 * (left_edges[too_narrow] + right_edges[too_narrow])
        left_edges[too_narrow] = centers - 0.5 * min_line_width_nm
        right_edges[too_narrow] = centers + 0.5 * min_line_width_nm

    soc_line = _rough_line_level_set(
        module=module,
        bounds=bounds,
        boundary_conditions=boundary_conditions,
        grid_delta_nm=grid_delta_nm,
        y_edges_nm=y_edges,
        left_edges_nm=left_edges,
        right_edges_nm=right_edges,
        z_min_nm=oxide_top_nm,
        z_max_nm=soc_top_nm,
    )
    domain.insertNextLevelSetAsMaterial(soc_line, module.Material.C)

    siarc_line = _rough_line_level_set(
        module=module,
        bounds=bounds,
        boundary_conditions=boundary_conditions,
        grid_delta_nm=grid_delta_nm,
        y_edges_nm=y_edges,
        left_edges_nm=left_edges,
        right_edges_nm=right_edges,
        z_min_nm=soc_top_nm,
        z_max_nm=siarc_top_nm,
    )
    domain.insertNextLevelSetAsMaterial(siarc_line, module.Material.ARC)
    domain.duplicateTopLevelSet(module.Material.Polymer)

    edge_df = pd.DataFrame(
        {
            "segment_id": np.arange(segment_count, dtype=int),
            "y_min_nm": y_edges[:-1],
            "y_max_nm": y_edges[1:],
            "y_center_nm": 0.5 * (y_edges[:-1] + y_edges[1:]),
            "left_edge_nm": left_edges,
            "right_edge_nm": right_edges,
            "line_width_nm": right_edges - left_edges,
            "left_offset_nm": left_offsets,
            "right_offset_nm": right_offsets,
        }
    )

    geometry_cfg = {
        "dimension": 3,
        "domain_width_nm": float(domain_width_nm),
        "line_length_nm": float(length_nm),
        "line_width_nm": float(line_width_nm),
        "grid_delta_nm": float(grid_delta_nm),
        "edge_rms_nm": float(edge_rms_nm),
        "edge_corr_nm": float(edge_corr_nm),
        "edge_segment_nm": float(edge_segment_nm),
        "roughness_seed": int(roughness_seed),
        "x_axis": "across-line",
        "y_axis": "line-length",
        "z_axis": "vertical",
    }
    stack_summary = {
        "domain_left_nm": -half_width,
        "domain_right_nm": half_width,
        "domain_front_nm": -half_length,
        "domain_back_nm": half_length,
        "substrate_top_nm": substrate_top_nm,
        "oxide_top_nm": oxide_top_nm,
        "soc_top_nm": soc_top_nm,
        "siarc_top_nm": siarc_top_nm,
        "silicon_buffer_nm": float(stack_cfg["silicon_buffer_nm"]),
        "oxide_nm": float(stack_cfg["oxide_nm"]),
        "soc_nm": float(stack_cfg["soc_nm"]),
        "siarc_nm": float(stack_cfg["siarc_nm"]),
        "line_width_nominal_nm": float(line_width_nm),
        "line_length_nm": float(length_nm),
        "seeded_left_ler_rms_nm": float(np.std(left_edges - np.polyval(np.polyfit(edge_df["y_center_nm"], left_edges, 1), edge_df["y_center_nm"]))),
        "seeded_right_ler_rms_nm": float(np.std(right_edges - np.polyval(np.polyfit(edge_df["y_center_nm"], right_edges, 1), edge_df["y_center_nm"]))),
        "seeded_lwr_rms_nm": float(np.std((right_edges - left_edges) - np.mean(right_edges - left_edges))),
    }
    return domain, geometry_cfg, stack_summary, edge_df


def _surface_material_ids(mesh: Any) -> list[int]:
    cell_data = mesh.getCellData()
    for index in range(int(cell_data.getScalarDataSize())):
        if str(cell_data.getScalarDataLabel(index)) == "MaterialIds":
            return [int(round(value)) for value in cell_data.getScalarData(index)]
    return []


def _material_nodes_dataframe(mesh: Any, material_id: int) -> pd.DataFrame:
    nodes = np.asarray([[float(v) for v in node] for node in mesh.getNodes()], dtype=float)
    if nodes.size == 0:
        return pd.DataFrame(columns=["node_id", "x_nm", "y_nm", "z_nm"])

    material_ids = _surface_material_ids(mesh)
    selected_node_ids: set[int] = set()
    triangles = list(mesh.getTriangles()) if hasattr(mesh, "getTriangles") else []
    lines = list(mesh.getLines()) if hasattr(mesh, "getLines") else []

    if material_ids and triangles and len(material_ids) == len(triangles):
        for tri_id, material in enumerate(material_ids):
            if int(material) == int(material_id):
                selected_node_ids.update(int(node_id) for node_id in triangles[tri_id])
    elif material_ids and lines and len(material_ids) == len(lines):
        for line_id, material in enumerate(material_ids):
            if int(material) == int(material_id):
                selected_node_ids.update(int(node_id) for node_id in lines[line_id])
    elif material_ids and len(material_ids) == len(nodes):
        selected_node_ids.update(int(idx) for idx, material in enumerate(material_ids) if int(material) == int(material_id))

    if not selected_node_ids:
        return pd.DataFrame(columns=["node_id", "x_nm", "y_nm", "z_nm"])

    rows = []
    for node_id in sorted(selected_node_ids):
        x_nm, y_nm, z_nm = nodes[node_id]
        rows.append({"node_id": int(node_id), "x_nm": float(x_nm), "y_nm": float(y_nm), "z_nm": float(z_nm)})
    return pd.DataFrame(rows)


def _top_z_near(nodes_df: pd.DataFrame, x_nm: float, y_nm: float, radius_nm: float) -> float:
    if nodes_df.empty:
        return float("nan")
    dx = nodes_df["x_nm"].to_numpy(dtype=float) - float(x_nm)
    dy = nodes_df["y_nm"].to_numpy(dtype=float) - float(y_nm)
    mask = (dx * dx + dy * dy) <= float(radius_nm) ** 2
    if not np.any(mask):
        return float("nan")
    return float(np.max(nodes_df.loc[mask, "z_nm"].to_numpy(dtype=float)))


def endpoint_observables_3d(
    *,
    surface_mesh: Any,
    material_legend: list[dict[str, Any]],
    geometry_cfg: dict[str, Any],
    stack_summary: dict[str, Any],
    process_time_s: float,
    output_samples_path: Path,
    oxide_clear_threshold_nm: float,
    samples_per_field: int,
    y_samples: int,
) -> dict[str, Any]:
    ids = _material_id_by_label(material_legend)
    oxide_nodes = _material_nodes_dataframe(surface_mesh, ids["OXIDE"])
    silicon_nodes = _material_nodes_dataframe(surface_mesh, ids["SILICON"])
    grid = float(geometry_cfg["grid_delta_nm"])
    radius = max(2.5 * grid, 8.0)

    domain_half = 0.5 * float(geometry_cfg["domain_width_nm"])
    line_half = 0.5 * float(geometry_cfg["line_width_nm"])
    margin = max(20.0, 4.0 * grid)
    x_samples = [
        *np.linspace(-domain_half + margin, -line_half - margin, int(samples_per_field)),
        *np.linspace(line_half + margin, domain_half - margin, int(samples_per_field)),
    ]
    length_half = 0.5 * float(geometry_cfg["line_length_nm"])
    y_margin = max(20.0, 4.0 * grid)
    y_values = np.linspace(-length_half + y_margin, length_half - y_margin, int(y_samples))

    substrate_top = float(stack_summary["substrate_top_nm"])
    oxide_top = float(stack_summary["oxide_top_nm"])
    oxide_thickness = oxide_top - substrate_top
    rows: list[dict[str, Any]] = []
    for y_nm in y_values:
        for x_nm in x_samples:
            oxide_z = _top_z_near(oxide_nodes, float(x_nm), float(y_nm), radius)
            silicon_z = _top_z_near(silicon_nodes, float(x_nm), float(y_nm), radius)
            oxide_remaining = max(0.0, oxide_z - substrate_top) if not math.isnan(oxide_z) else 0.0
            silicon_recess = max(0.0, substrate_top - silicon_z) if not math.isnan(silicon_z) else 0.0
            oxide_clear = oxide_remaining <= float(oxide_clear_threshold_nm)
            rows.append(
                {
                    "process_time_s": float(process_time_s),
                    "x_nm": float(x_nm),
                    "y_nm": float(y_nm),
                    "oxide_top_z_nm": oxide_z,
                    "silicon_top_z_nm": silicon_z,
                    "oxide_remaining_nm": float(oxide_remaining),
                    "oxide_removed_nm": float(max(0.0, oxide_thickness - oxide_remaining)),
                    "silicon_recess_nm": float(silicon_recess),
                    "oxide_clear": bool(oxide_clear),
                }
            )

    df = pd.DataFrame(rows)
    save_dataframe(df, output_samples_path)
    if df.empty:
        raise RuntimeError("3D endpoint sampling produced no rows.")
    return {
        "process_time_s": float(process_time_s),
        "sample_count": int(len(df)),
        "oxide_remaining_mean_nm": float(df["oxide_remaining_nm"].mean()),
        "oxide_remaining_min_nm": float(df["oxide_remaining_nm"].min()),
        "oxide_removed_mean_nm": float(df["oxide_removed_nm"].mean()),
        "oxide_clear_fraction": float(df["oxide_clear"].mean()),
        "oxide_clear_pct": float(100.0 * df["oxide_clear"].mean()),
        "first_si_exposure_detected": bool(df["oxide_clear"].any()),
        "silicon_recess_mean_nm": float(df["silicon_recess_nm"].mean()),
        "silicon_recess_max_nm": float(df["silicon_recess_nm"].max()),
        "endpoint_sampling_radius_nm": float(radius),
        "endpoint_samples_csv": str(output_samples_path.resolve()),
    }


def strip_domain_copy_3d(domain: Any, material_labels: list[str]) -> Any:
    module = viennaps_required()
    stripped = module.d3.Domain()
    stripped.deepCopy(domain)
    material_by_label = {
        "SOC": module.Material.C,
        "SIARC": module.Material.ARC,
        "Polymer": module.Material.Polymer,
    }
    for label in material_labels:
        material = material_by_label[label]
        if material in stripped.getMaterialsInDomain():
            stripped.removeMaterial(material)
    if hasattr(stripped, "removeStrayPoints"):
        stripped.removeStrayPoints()
    return stripped


def measure_oxide_ler(
    *,
    surface_mesh: Any,
    material_legend: list[dict[str, Any]],
    geometry_cfg: dict[str, Any],
    stack_summary: dict[str, Any],
    output_dir: Path,
    prefix: str,
) -> dict[str, Any]:
    output = ensure_directory(output_dir)
    ids = _material_id_by_label(material_legend)
    oxide_nodes = _material_nodes_dataframe(surface_mesh, ids["OXIDE"])
    if oxide_nodes.empty:
        raise RuntimeError("No oxide nodes were found for LER extraction.")

    grid = float(geometry_cfg["grid_delta_nm"])
    length_half = 0.5 * float(geometry_cfg["line_length_nm"])
    line_half = 0.5 * float(geometry_cfg["line_width_nm"])
    oxide_top = float(stack_summary["oxide_top_nm"])
    y_step = max(float(geometry_cfg.get("edge_segment_nm", 10.0)), grid)
    y_values = np.arange(-length_half + 2.0 * y_step, length_half - 2.0 * y_step + 1.0e-9, y_step)
    top_band_nm = max(12.0, 3.0 * grid)
    x_limit_nm = line_half + max(40.0, 8.0 * float(geometry_cfg.get("edge_rms_nm", 0.0)) + 4.0 * grid)

    rows: list[dict[str, Any]] = []
    for y_nm in y_values:
        y_mask = np.abs(oxide_nodes["y_nm"].to_numpy(dtype=float) - float(y_nm)) <= 0.55 * y_step
        x_values = oxide_nodes["x_nm"].to_numpy(dtype=float)
        z_values = oxide_nodes["z_nm"].to_numpy(dtype=float)
        candidate_mask = (
            y_mask
            & (np.abs(x_values) <= x_limit_nm)
            & (z_values >= oxide_top - top_band_nm)
        )
        candidate_x = x_values[candidate_mask]
        candidate_z = z_values[candidate_mask]
        if candidate_x.size < 4:
            rows.append(
                {
                    "y_nm": float(y_nm),
                    "left_edge_nm": float("nan"),
                    "right_edge_nm": float("nan"),
                    "center_nm": float("nan"),
                    "line_width_nm": float("nan"),
                    "node_count": int(candidate_x.size),
                    "valid": False,
                }
            )
            continue
        rows.append(
            {
                "y_nm": float(y_nm),
                "left_edge_nm": float(np.min(candidate_x)),
                "right_edge_nm": float(np.max(candidate_x)),
                "center_nm": float(0.5 * (np.min(candidate_x) + np.max(candidate_x))),
                "line_width_nm": float(np.max(candidate_x) - np.min(candidate_x)),
                "top_z_mean_nm": float(np.mean(candidate_z)),
                "node_count": int(candidate_x.size),
                "valid": True,
            }
        )

    trace_df = pd.DataFrame(rows)
    valid = trace_df[trace_df["valid"]].copy()
    if len(valid) < 5:
        raise RuntimeError(f"LER extraction confidence is too low: only {len(valid)} valid y samples.")

    def residuals(values: np.ndarray, y: np.ndarray) -> np.ndarray:
        coeff = np.polyfit(y, values, 1)
        return values - np.polyval(coeff, y)

    y_valid = valid["y_nm"].to_numpy(dtype=float)
    left_resid = residuals(valid["left_edge_nm"].to_numpy(dtype=float), y_valid)
    right_resid = residuals(valid["right_edge_nm"].to_numpy(dtype=float), y_valid)
    width_resid = residuals(valid["line_width_nm"].to_numpy(dtype=float), y_valid)
    center_resid = residuals(valid["center_nm"].to_numpy(dtype=float), y_valid)

    valid.loc[:, "left_residual_nm"] = left_resid
    valid.loc[:, "right_residual_nm"] = right_resid
    valid.loc[:, "width_residual_nm"] = width_resid
    valid.loc[:, "center_residual_nm"] = center_resid
    trace_df = trace_df.merge(
        valid[["y_nm", "left_residual_nm", "right_residual_nm", "width_residual_nm", "center_residual_nm"]],
        on="y_nm",
        how="left",
    )

    left_ler = float(np.std(left_resid, ddof=0))
    right_ler = float(np.std(right_resid, ddof=0))
    combined_ler = float(np.sqrt(0.5 * (left_ler**2 + right_ler**2)))
    lwr = float(np.std(width_resid, ddof=0))
    mean_width = float(valid["line_width_nm"].mean())
    expected_width = float(geometry_cfg["line_width_nm"])
    isolation_limit = expected_width + max(40.0, 4.0 * float(geometry_cfg.get("edge_rms_nm", 0.0)) + 6.0 * grid)
    oxide_feature_isolated = bool(mean_width <= isolation_limit)
    isolation_warning = (
        ""
        if oxide_feature_isolated
        else (
            "Oxide top feature is not isolated yet; measurement is likely sampling a "
            "blanket or uncleared oxide top surface."
        )
    )
    edge_confidence = float(len(valid) / max(1, len(trace_df)))
    if not oxide_feature_isolated:
        edge_confidence *= 0.25
    metrics = {
        "prefix": str(prefix),
        "line_edge_rms_left_nm": left_ler,
        "line_edge_rms_right_nm": right_ler,
        "line_edge_rms_combined_nm": combined_ler,
        "line_edge_3sigma_left_nm": 3.0 * left_ler,
        "line_edge_3sigma_right_nm": 3.0 * right_ler,
        "line_width_roughness_rms_nm": lwr,
        "line_width_roughness_3sigma_nm": 3.0 * lwr,
        "line_center_wander_rms_nm": float(np.std(center_resid, ddof=0)),
        "mean_line_width_nm": mean_width,
        "median_line_width_nm": float(valid["line_width_nm"].median()),
        "valid_y_sample_count": int(len(valid)),
        "total_y_sample_count": int(len(trace_df)),
        "edge_confidence": edge_confidence,
        "oxide_feature_isolated": oxide_feature_isolated,
        "expected_line_width_nm": expected_width,
        "isolation_width_limit_nm": float(isolation_limit),
        "isolation_warning": isolation_warning,
        "measurement_floor_warning": f"LER is grid-limited; grid_delta_nm={grid:g}.",
        "top_band_nm": float(top_band_nm),
        "x_limit_nm": float(x_limit_nm),
    }

    traces_csv = output / "oxide_edge_traces.csv"
    metrics_csv = output / "oxide_ler_metrics.csv"
    summary_yaml = output / "oxide_ler_summary.yaml"
    edge_vtp = output / "oxide_ler_edges.vtp"
    overlay_png = output / "oxide_ler_overlay.png"
    save_dataframe(trace_df, traces_csv)
    save_dataframe(pd.DataFrame([metrics]), metrics_csv)
    write_yaml({**metrics, "outputs": {"oxide_edge_traces_csv": str(traces_csv.resolve()), "oxide_ler_edges_vtp": str(edge_vtp.resolve()), "oxide_ler_overlay_png": str(overlay_png.resolve())}}, summary_yaml)
    _write_edge_trace_vtp(valid, edge_vtp)
    _plot_ler_overlay(valid, metrics, overlay_png)
    metrics["outputs"] = {
        "oxide_edge_traces_csv": str(traces_csv.resolve()),
        "oxide_ler_metrics_csv": str(metrics_csv.resolve()),
        "oxide_ler_summary_yaml": str(summary_yaml.resolve()),
        "oxide_ler_edges_vtp": str(edge_vtp.resolve()),
        "oxide_ler_overlay_png": str(overlay_png.resolve()),
    }
    return metrics


def _write_edge_trace_vtp(edge_df: pd.DataFrame, output_path: Path) -> None:
    points = []
    for side in ["left_edge_nm", "right_edge_nm"]:
        for row in edge_df.itertuples(index=False):
            points.append((float(getattr(row, side)), float(row.y_nm), 0.0))
    n = len(edge_df)
    connectivity = " ".join([str(i) for i in range(n)] + [str(i) for i in range(n, 2 * n)])
    offsets = f"{n} {2 * n}"
    point_text = "\n".join(f"{x:.9g} {y:.9g} {z:.9g}" for x, y, z in points)
    xml = f"""<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">
  <PolyData>
    <Piece NumberOfPoints="{2 * n}" NumberOfLines="2">
      <Points>
        <DataArray type="Float32" NumberOfComponents="3" format="ascii">
          {point_text}
        </DataArray>
      </Points>
      <Lines>
        <DataArray type="Int32" Name="connectivity" format="ascii">
          {connectivity}
        </DataArray>
        <DataArray type="Int32" Name="offsets" format="ascii">
          {offsets}
        </DataArray>
      </Lines>
    </Piece>
  </PolyData>
</VTKFile>
"""
    write_text(xml, output_path)


def _plot_ler_overlay(edge_df: pd.DataFrame, metrics: dict[str, Any], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(edge_df["y_nm"], edge_df["left_edge_nm"], label="left edge")
    ax.plot(edge_df["y_nm"], edge_df["right_edge_nm"], label="right edge")
    ax.set_xlabel("line length y (nm)")
    ax.set_ylabel("edge x (nm)")
    ax.set_title(
        "Oxide top-feature LER after strip\n"
        f"combined RMS={metrics['line_edge_rms_combined_nm']:.2f} nm, "
        f"LWR RMS={metrics['line_width_roughness_rms_nm']:.2f} nm"
    )
    ax.legend(loc="best")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _write_flux_outputs_3d(module: Any, mesh: Any, output_dir: Path, prefix: str) -> dict[str, str]:
    output = ensure_directory(output_dir)
    vtp_path = output / f"{prefix}_flux_mesh.vtp"
    samples_path = output / f"{prefix}_flux_samples.csv"
    summary_path = output / f"{prefix}_flux_summary.csv"
    inventory_path = output / f"{prefix}_flux_inventory.yaml"
    module.ls.VTKWriter(mesh, str(vtp_path)).apply()

    nodes = mesh.getNodes()
    rows: list[dict[str, Any]] = []
    for sample_id, node in enumerate(nodes):
        rows.append({"sample_id": int(sample_id), "x_nm": float(node[0]), "y_nm": float(node[1]), "z_nm": float(node[2])})
    df = pd.DataFrame(rows)
    cell_data = mesh.getCellData()
    if not df.empty:
        for index in range(int(cell_data.getScalarDataSize())):
            label = str(cell_data.getScalarDataLabel(index))
            values = list(cell_data.getScalarData(index))
            if len(values) == len(df):
                df[label] = [float(value) for value in values]
        for index in range(int(cell_data.getVectorDataSize())):
            label = str(cell_data.getVectorDataLabel(index))
            values = list(cell_data.getVectorData(index))
            if len(values) == len(df):
                for component, suffix in enumerate(["x", "y", "z"]):
                    df[f"{label}_{suffix}"] = [float(value[component]) for value in values]
    save_dataframe(df, samples_path)
    save_dataframe(summarize_flux_dataframe(df), summary_path)
    inventory = mesh_data_inventory(mesh)
    inventory["outputs"] = {
        "flux_mesh_vtp": str(vtp_path.resolve()),
        "flux_samples_csv": str(samples_path.resolve()),
        "flux_summary_csv": str(summary_path.resolve()),
    }
    write_yaml(inventory, inventory_path)
    return {
        "flux_mesh_vtp": str(vtp_path.resolve()),
        "flux_samples_csv": str(samples_path.resolve()),
        "flux_summary_csv": str(summary_path.resolve()),
        "flux_inventory_yaml": str(inventory_path.resolve()),
    }


def run_native_pcm_3d_ler_case(args: argparse.Namespace) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)
    config = load_pcm_config(Path(args.config))
    case_config, case_meta = select_pcm_case_config(config, args.case_id)
    case_config = _with_solver_overrides(
        case_config,
        args.rays_per_point,
        args.max_reflections,
        num_threads=args.num_threads,
        flux_engine=args.flux_engine,
    )
    save_volume = _parse_bool(args.save_volume)

    output_dir = ensure_directory(args.output_dir)
    geometry_dir = ensure_directory(output_dir / "geometry_outputs")
    metrics_dir = ensure_directory(output_dir / "metric_extractors")
    transport_dir = ensure_directory(output_dir / "transport_outputs")
    ler_dir = ensure_directory(output_dir / "ler_outputs")

    domain, geometry_cfg, stack_summary, seeded_edges = build_rough_3d_line_stack(
        case_config=case_config,
        line_width_nm=args.line_width_nm,
        length_nm=args.length_nm,
        domain_width_nm=args.domain_width_nm,
        grid_delta_nm=args.grid_delta_nm,
        edge_rms_nm=args.edge_rms_nm,
        edge_corr_nm=args.edge_corr_nm,
        edge_segment_nm=args.edge_segment_nm,
        roughness_seed=args.roughness_seed,
    )
    material_legend = _build_material_legend(domain, case_config)
    write_yaml({"materials": material_legend}, output_dir / "material_id_legend.yaml")
    save_dataframe(seeded_edges, metrics_dir / "seeded_line_edges.csv")

    surface_series: list[tuple[float, Path]] = []
    hull_series: list[tuple[float, Path]] = []
    volume_series: list[tuple[float, Path]] = []
    timeline_rows: list[dict[str, Any]] = []

    elapsed_s = 0.0
    first_si_exposure_time_s: float | None = None
    overetch_stop_time_s: float | None = None

    def save_step(step_index: int, prefix: str) -> dict[str, Any]:
        mesh_paths = _save_domain_meshes(domain, geometry_dir, prefix, save_volume=save_volume)
        surface_series.append((elapsed_s, mesh_paths["surface_vtp"]))
        hull_series.append((elapsed_s, mesh_paths["hull_vtp"]))
        if mesh_paths["volume_vtu"] is not None:
            volume_series.append((elapsed_s, mesh_paths["volume_vtu"]))
        obs = endpoint_observables_3d(
            surface_mesh=domain.getSurfaceMesh(),
            material_legend=material_legend,
            geometry_cfg=geometry_cfg,
            stack_summary=stack_summary,
            process_time_s=elapsed_s,
            output_samples_path=metrics_dir / f"{prefix}_endpoint_samples.csv",
            oxide_clear_threshold_nm=args.oxide_clear_threshold_nm,
            samples_per_field=args.endpoint_samples_per_field,
            y_samples=args.endpoint_y_samples,
        )
        row = {
            "step_index": int(step_index),
            "prefix": prefix,
            "process_apply_called": bool(step_index > 0),
            **obs,
            "surface_vtp": str(mesh_paths["surface_vtp"].resolve()),
            "hull_vtp": str(mesh_paths["hull_vtp"].resolve()),
            "volume_vtu": str(mesh_paths["volume_vtu"].resolve()) if mesh_paths["volume_vtu"] is not None else "",
        }
        timeline_rows.append(row)
        return row

    save_step(0, "step_000")

    step_index = 0
    if not args.geometry_only:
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
            process = _build_process_3d(domain, _with_duration(case_config, step_duration_s))
            process.apply()
            elapsed_s += step_duration_s
            row = save_step(step_index, f"step_{step_index:03d}")
            if first_si_exposure_time_s is None and bool(row["first_si_exposure_detected"]):
                first_si_exposure_time_s = float(elapsed_s)
                overetch_stop_time_s = min(float(args.max_time_s), first_si_exposure_time_s * (1.0 + float(args.overetch_fraction)))

    final_raw_meshes = _save_domain_meshes(domain, geometry_dir, "final_raw", save_volume=save_volume)
    stripped = strip_domain_copy_3d(domain, STRIPPED_MATERIAL_LABELS)
    stripped_meshes = _save_domain_meshes(stripped, geometry_dir, "final_stripped", save_volume=save_volume)
    stripped_legend = _build_material_legend(stripped, case_config)

    ler_metrics = measure_oxide_ler(
        surface_mesh=stripped.getSurfaceMesh(),
        material_legend=stripped_legend,
        geometry_cfg=geometry_cfg,
        stack_summary=stack_summary,
        output_dir=ler_dir,
        prefix="final_stripped",
    )

    final_flux_outputs: dict[str, str] = {}
    if not args.no_final_flux and not args.geometry_only:
        flux_mesh = _build_process_3d(domain, _with_duration(case_config, float(args.chunk_time_s))).calculateFlux()
        final_flux_outputs = _write_flux_outputs_3d(module, flux_mesh, ensure_directory(transport_dir / "final"), "final")

    surface_pvd = write_pvd_collection(geometry_dir / "native_3d_surface_timeseries.pvd", surface_series)
    hull_pvd = write_pvd_collection(geometry_dir / "native_3d_hull_timeseries.pvd", hull_series)
    volume_pvd = write_pvd_collection(geometry_dir / "native_3d_volume_timeseries.pvd", volume_series) if volume_series else None
    timeline_df = pd.DataFrame(timeline_rows)
    save_dataframe(timeline_df, output_dir / "native_3d_endpoint_timeline.csv")

    final_row = timeline_rows[-1]
    etch_rate_a_per_s = 10.0 * float(final_row["oxide_removed_mean_nm"]) / max(float(final_row["process_time_s"]), 1.0e-9)
    seeded_roughness = float(args.edge_rms_nm) > 0.0
    mode = "native_viennaps_3d_seeded_initial_roughness_ler" if seeded_roughness else "native_viennaps_3d_smooth_line_ler_probe"
    roughness_scope = "incoming_SiARC_SOC_mask_edges" if seeded_roughness else "none"
    summary = {
        "mode": mode,
        "case_id": str(case_meta["case_id"]),
        "case_description": str(case_meta.get("description", "")),
        "process_model_name": "ps.d3.FluorocarbonEtching",
        "process_apply_called": bool(not args.geometry_only and step_index > 0),
        "calculate_flux_called": bool(final_flux_outputs),
        "seeded_roughness": bool(seeded_roughness),
        "seeded_roughness_scope": roughness_scope,
        "physical_ler_growth_model_enabled": False,
        "volume_export_enabled": bool(save_volume),
        "stripped_materials": STRIPPED_MATERIAL_LABELS,
        "geometry_only": bool(args.geometry_only),
        "chunk_time_s": float(args.chunk_time_s),
        "max_time_s": float(args.max_time_s),
        "overetch_fraction": float(args.overetch_fraction),
        "first_si_exposure_time_s": first_si_exposure_time_s,
        "overetch_stop_time_s": overetch_stop_time_s,
        "final_process_time_s": float(final_row["process_time_s"]),
        "final_oxide_clear_pct": float(final_row["oxide_clear_pct"]),
        "final_oxide_remaining_mean_nm": float(final_row["oxide_remaining_mean_nm"]),
        "final_silicon_recess_max_nm": float(final_row["silicon_recess_max_nm"]),
        "oxide_etch_rate_A_per_s_mean_field": float(etch_rate_a_per_s) if float(final_row["process_time_s"]) > 0 else 0.0,
        "step_count": int(step_index),
        "geometry": geometry_cfg,
        "stack": stack_summary,
        "process": case_config["process"],
        "solver": case_config["solver"],
        "native_runtime": runtime_metadata(module, case_config["solver"]),
        "ler_metrics": ler_metrics,
        "outputs": {
            "native_3d_surface_timeseries": str(surface_pvd.resolve()),
            "native_3d_hull_timeseries": str(hull_pvd.resolve()),
            "native_3d_volume_timeseries": str(volume_pvd.resolve()) if volume_pvd is not None else "",
            "final_raw_surface_vtp": str(final_raw_meshes["surface_vtp"].resolve()),
            "final_raw_volume_vtu": str(final_raw_meshes["volume_vtu"].resolve()) if final_raw_meshes["volume_vtu"] is not None else "",
            "final_stripped_surface_vtp": str(stripped_meshes["surface_vtp"].resolve()),
            "final_stripped_volume_vtu": str(stripped_meshes["volume_vtu"].resolve()) if stripped_meshes["volume_vtu"] is not None else "",
            "timeline_csv": str((output_dir / "native_3d_endpoint_timeline.csv").resolve()),
            "seeded_line_edges_csv": str((metrics_dir / "seeded_line_edges.csv").resolve()),
            "material_id_legend": str((output_dir / "material_id_legend.yaml").resolve()),
            "final_flux_outputs": final_flux_outputs,
        },
        "notes": [
            "This is a native ViennaPS d3.Process fluorocarbon etch path.",
            "If edge_rms_nm is nonzero, roughness is a controlled incoming SiARC/SOC mask-edge input, not predictive plasma-generated roughening.",
            "The default edge_rms_nm is zero so this runner does not seed apparent LER unless explicitly requested.",
            "Dynamic plasma-driven LER growth from ion/neutral/polymer exposure is not implemented in this first pass.",
            "Native flux and polymer observables are exported for future physically informed roughness correlation.",
            "SOC, SIARC, and Polymer are stripped by native material removal on a domain copy before oxide LER extraction.",
        ],
    }
    write_yaml(summary, output_dir / "native_3d_ler_summary.yaml")
    write_text(
        "\n".join(
            [
                f"mode: {summary['mode']}",
                f"case_id: {summary['case_id']}",
                "process_model_name: ps.d3.FluorocarbonEtching",
                f"process_apply_called: {summary['process_apply_called']}",
                f"seeded_roughness: {summary['seeded_roughness']}",
                f"seeded_roughness_scope: {summary['seeded_roughness_scope']}",
                f"volume_export_enabled: {summary['volume_export_enabled']}",
                f"geometry_only: {summary['geometry_only']}",
                f"first_si_exposure_time_s: {first_si_exposure_time_s}",
                f"final_process_time_s: {summary['final_process_time_s']}",
                f"final_silicon_recess_max_nm: {summary['final_silicon_recess_max_nm']:.3f}",
                f"line_edge_rms_combined_nm: {ler_metrics['line_edge_rms_combined_nm']:.3f}",
                f"oxide_feature_isolated: {ler_metrics['oxide_feature_isolated']}",
                f"native_3d_volume_timeseries: {volume_pvd.resolve() if volume_pvd is not None else ''}",
            ]
        )
        + "\n",
        output_dir / "native_3d_ler_log.txt",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run native ViennaPS 3D 1 um line etch and oxide LER measurement.")
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "native_pcm_transport.yaml"))
    parser.add_argument("--case-id", type=str, default="low_energy")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "native_pcm_3d_ler" / "low_energy_smooth_1um")
    parser.add_argument("--line-width-nm", type=float, default=80.0)
    parser.add_argument("--length-nm", type=float, default=1000.0)
    parser.add_argument("--domain-width-nm", type=float, default=800.0)
    parser.add_argument("--grid-delta-nm", type=float, default=4.0)
    parser.add_argument("--edge-rms-nm", type=float, default=0.0)
    parser.add_argument("--edge-corr-nm", type=float, default=50.0)
    parser.add_argument("--edge-segment-nm", type=float, default=10.0)
    parser.add_argument("--roughness-seed", type=int, default=1337)
    parser.add_argument("--chunk-time-s", type=float, default=12.0)
    parser.add_argument("--max-time-s", type=float, default=170.0)
    parser.add_argument("--overetch-fraction", type=float, default=0.15)
    parser.add_argument("--rays-per-point", type=int, default=80)
    parser.add_argument("--max-reflections", type=int, default=1)
    parser.add_argument("--num-threads", type=int, default=None, help="ViennaPS thread count. Defaults to auto/all visible CPUs.")
    parser.add_argument("--flux-engine", type=str, default=None, help="ViennaPS flux engine, e.g. AUTO, CPU_TRIANGLE, or AUTO_GPU_IF_AVAILABLE.")
    parser.add_argument("--save-volume", type=str, default="false", help="Save 3D VTU volume meshes. Surface/hull VTP is the default for interactive 3D runs.")
    parser.add_argument("--x-samples-per-window", type=int, default=21)
    parser.add_argument("--oxide-clear-threshold-nm", type=float, default=2.0)
    parser.add_argument("--endpoint-samples-per-field", type=int, default=21)
    parser.add_argument("--endpoint-y-samples", type=int, default=11)
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--no-final-flux", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    summary = run_native_pcm_3d_ler_case(args)
    print(f"Native 3D LER run completed: {summary['case_id']}")
    print(f"Summary: {Path(args.output_dir) / 'native_3d_ler_summary.yaml'}")


if __name__ == "__main__":
    main()
