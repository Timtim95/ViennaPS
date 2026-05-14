from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_yaml
from native_endpoint_utils import material_id_by_label, material_top_y_samples, mesh_material_line_lengths
from native_flux_utils import flux_mesh_dataframe
from native_profile_utils import write_pvd_collection
from run_native_explicit_line_case import (
    _box_level_set,
    _build_material_legend,
    _plane_level_set,
    build_process,
    viennaps_required,
)


FLUX_FIELDS = ["ionSputterFlux", "ionEnhancedFlux", "ionpeFlux", "etchantFlux", "polyFlux"]


def select_pcm_case_config(config: dict[str, Any], case_id: str | None) -> tuple[dict[str, Any], dict[str, str]]:
    if not case_id:
        return config, {"case_id": "base", "description": "Base PCM transport config."}
    for case in config.get("sensitivity", {}).get("cases", []):
        if str(case.get("case_id")) == str(case_id):
            return deep_merge_dicts(config, case.get("overrides", {})), {
                "case_id": str(case.get("case_id")),
                "description": str(case.get("description", "")),
            }
    raise ValueError(f"PCM case `{case_id}` was not found in sensitivity.cases.")


def select_pcm_layout(case_config: dict[str, Any], layout_id: str | None) -> tuple[dict[str, Any], str]:
    geometry_cfg = case_config["geometry"]
    layouts = geometry_cfg.get("layouts", {})
    selected_id = str(layout_id or geometry_cfg.get("default_layout", "representative_mix"))
    if selected_id not in layouts:
        raise ValueError(f"PCM layout `{selected_id}` was not found in geometry.layouts.")
    layout = dict(layouts[selected_id])
    features = list(layout.get("features", []))
    if not features:
        raise ValueError(f"PCM layout `{selected_id}` does not define any line features.")
    return layout, selected_id


def pcm_geometry_for_layout(case_config: dict[str, Any], layout: dict[str, Any]) -> dict[str, Any]:
    geometry_cfg = dict(case_config["geometry"])
    features = [dict(feature) for feature in layout.get("features", [])]
    sample_windows = [dict(window) for window in layout.get("sample_windows", [])]
    geometry_cfg["pcm_features"] = features
    geometry_cfg["pcm_sample_windows"] = sample_windows
    geometry_cfg["line_centers_nm"] = [float(feature["center_nm"]) for feature in features]
    geometry_cfg["line_widths_nm"] = [float(feature["width_nm"]) for feature in features]
    geometry_cfg["line_width_nm"] = float(min(geometry_cfg["line_widths_nm"]))
    geometry_cfg["line_count"] = len(features)
    return geometry_cfg


def _feature_window(feature: dict[str, Any]) -> dict[str, Any]:
    center_nm = float(feature["center_nm"])
    half_width_nm = 0.5 * float(feature["width_nm"])
    return {
        "feature_id": str(feature["feature_id"]),
        "group": str(feature.get("group", "unknown")),
        "role": str(feature.get("role", "unknown")),
        "center_nm": center_nm,
        "width_nm": float(feature["width_nm"]),
        "left_nm": center_nm - half_width_nm,
        "right_nm": center_nm + half_width_nm,
    }


def build_pcm_line_stack(case_config: dict[str, Any], layout_id: str | None = None) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    module = viennaps_required()
    layout, selected_layout_id = select_pcm_layout(case_config, layout_id)
    geometry_cfg = pcm_geometry_for_layout(case_config, layout)
    stack_cfg = case_config["stack"]
    units_cfg = case_config.get("units", {})

    module.setDimension(int(geometry_cfg.get("dimension", 2)))
    module.Length.setUnit(str(units_cfg.get("length", "nm")))
    module.Time.setUnit(str(units_cfg.get("time", "s")))

    domain_half_width_nm = 0.5 * float(geometry_cfg["domain_width_nm"])
    grid_delta_nm = float(geometry_cfg["grid_delta_nm"])
    boundary_conditions = [
        module.BoundaryType.REFLECTIVE_BOUNDARY,
        module.BoundaryType.INFINITE_BOUNDARY,
    ]
    bounds = [-domain_half_width_nm, domain_half_width_nm, -1.0, 1.0]

    substrate_top_nm = float(stack_cfg["silicon_buffer_nm"])
    oxide_top_nm = substrate_top_nm + float(stack_cfg["oxide_nm"])
    soc_top_nm = oxide_top_nm + float(stack_cfg["soc_nm"])
    siarc_top_nm = soc_top_nm + float(stack_cfg["siarc_nm"])

    feature_windows = [_feature_window(feature) for feature in layout["features"]]
    for window in feature_windows:
        if window["left_nm"] <= -domain_half_width_nm or window["right_nm"] >= domain_half_width_nm:
            raise ValueError(
                f"PCM feature {window['feature_id']} extends outside the domain "
                f"{-domain_half_width_nm:g} to {domain_half_width_nm:g} nm."
            )

    domain = module.Domain(bounds=bounds, boundaryConditions=boundary_conditions, gridDelta=grid_delta_nm)
    domain.insertNextLevelSetAsMaterial(
        _plane_level_set(bounds, boundary_conditions, grid_delta_nm, substrate_top_nm),
        module.Material.Si,
        wrapLowerLevelSet=True,
    )
    domain.insertNextLevelSetAsMaterial(
        _plane_level_set(bounds, boundary_conditions, grid_delta_nm, oxide_top_nm),
        module.Material.SiO2,
    )
    for window in feature_windows:
        domain.insertNextLevelSetAsMaterial(
            _box_level_set(
                bounds,
                boundary_conditions,
                grid_delta_nm,
                window["left_nm"],
                oxide_top_nm,
                window["right_nm"],
                soc_top_nm,
            ),
            module.Material.C,
        )
    for window in feature_windows:
        domain.insertNextLevelSetAsMaterial(
            _box_level_set(
                bounds,
                boundary_conditions,
                grid_delta_nm,
                window["left_nm"],
                soc_top_nm,
                window["right_nm"],
                siarc_top_nm,
            ),
            module.Material.ARC,
        )
    domain.duplicateTopLevelSet(module.Material.Polymer)

    stack_summary = {
        "layout_id": selected_layout_id,
        "layout_description": str(layout.get("description", "")),
        "domain_left_nm": float(-domain_half_width_nm),
        "domain_right_nm": float(domain_half_width_nm),
        "line_count": int(len(feature_windows)),
        "line_centers_nm": [float(window["center_nm"]) for window in feature_windows],
        "line_windows_nm": feature_windows,
        "pcm_features": feature_windows,
        "sample_windows": [dict(window) for window in layout.get("sample_windows", [])],
        "substrate_top_nm": float(substrate_top_nm),
        "oxide_top_nm": float(oxide_top_nm),
        "soc_top_nm": float(soc_top_nm),
        "siarc_top_nm": float(siarc_top_nm),
    }
    case_config = deep_merge_dicts(case_config, {"geometry": geometry_cfg})
    return domain, stack_summary, case_config


def save_pcm_domain_meshes(
    domain: Any,
    output_dir: Path | str,
    prefix: str,
    *,
    save_hull: bool = True,
    save_volume: bool = True,
) -> dict[str, Path | None]:
    output = ensure_directory(output_dir)
    surface = output / f"{prefix}_surface_interfaces.vtp"
    domain.saveSurfaceMesh(str(surface), True)
    hull_vtp: Path | None = None
    volume_vtu: Path | None = None
    if save_hull:
        hull = output / f"{prefix}_hull"
        domain.saveHullMesh(str(hull), 0.0)
        hull_vtp = hull.with_suffix(".vtp")
    if save_volume:
        volume = output / f"{prefix}_volume"
        domain.saveVolumeMesh(str(volume))
        volume_vtu = output / f"{prefix}_volume_volume.vtu"
    return {
        "surface_vtp": surface,
        "hull_vtp": hull_vtp,
        "volume_vtu": volume_vtu,
    }


def _window_x_samples(window: dict[str, Any], x_samples_per_window: int) -> list[float]:
    return [
        float(value)
        for value in np.linspace(float(window["left_nm"]), float(window["right_nm"]), int(x_samples_per_window))
    ]


def pcm_window_observables(
    surface_mesh: Any,
    case_config: dict[str, Any],
    stack_summary: dict[str, Any],
    material_legend: list[dict[str, Any]],
    process_time_s: float,
    output_samples_path: Path | str,
    x_samples_per_window: int = 31,
    oxide_clear_threshold_nm: float = 2.0,
) -> pd.DataFrame:
    ids = material_id_by_label(material_legend)
    if "OXIDE" not in ids or "SILICON" not in ids:
        raise ValueError("PCM endpoint observables require OXIDE and SILICON material IDs.")

    substrate_top_nm = float(stack_summary["substrate_top_nm"])
    oxide_top_nm = float(stack_summary["oxide_top_nm"])
    oxide_thickness_nm = max(1.0e-9, oxide_top_nm - substrate_top_nm)

    rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for window in stack_summary.get("sample_windows", []):
        x_samples = _window_x_samples(window, x_samples_per_window)
        oxide_y = material_top_y_samples(surface_mesh, ids["OXIDE"], x_samples)
        silicon_y = material_top_y_samples(surface_mesh, ids["SILICON"], x_samples)
        oxide_remaining_values: list[float] = []
        silicon_recess_values: list[float] = []
        sample_oxide_clear_flags: list[bool] = []
        valid_count = 0
        clear_count = 0
        for x_nm, oxide_top_y, silicon_top_y in zip(x_samples, oxide_y, silicon_y):
            has_oxide = not math.isnan(float(oxide_top_y))
            has_silicon = not math.isnan(float(silicon_top_y))
            valid_count += int(has_oxide or has_silicon)
            oxide_remaining_nm = max(0.0, float(oxide_top_y) - substrate_top_nm) if has_oxide else 0.0
            silicon_recess_nm = max(0.0, substrate_top_nm - float(silicon_top_y)) if has_silicon else 0.0
            is_clear = oxide_remaining_nm <= oxide_clear_threshold_nm
            clear_count += int(is_clear)
            oxide_remaining_values.append(float(oxide_remaining_nm))
            silicon_recess_values.append(float(silicon_recess_nm))
            sample_oxide_clear_flags.append(bool(is_clear))
            sample_rows.append(
                {
                    "process_time_s": float(process_time_s),
                    "window_id": str(window["window_id"]),
                    "group": str(window.get("group", "unknown")),
                    "role": str(window.get("role", "unknown")),
                    "x_nm": float(x_nm),
                    "oxide_top_y_nm": float(oxide_top_y) if has_oxide else float("nan"),
                    "silicon_top_y_nm": float(silicon_top_y) if has_silicon else float("nan"),
                    "oxide_remaining_nm": float(oxide_remaining_nm),
                    "silicon_recess_nm": float(silicon_recess_nm),
                    "oxide_clear": bool(is_clear),
                }
            )

        valid_fraction = valid_count / max(1, len(x_samples))
        oxide_remaining = np.array(oxide_remaining_values, dtype=float)
        silicon_recess = np.array(silicon_recess_values, dtype=float)
        oxide_clear_flags = np.array(sample_oxide_clear_flags, dtype=bool)
        edge_count = max(1, int(math.ceil(0.20 * len(x_samples))))
        center_span = max(1, int(math.ceil(0.25 * len(x_samples))))
        center_start = max(0, len(x_samples) // 2 - center_span // 2)
        center_stop = min(len(x_samples), center_start + center_span)
        edge_indices = np.unique(np.concatenate((np.arange(edge_count), np.arange(len(x_samples) - edge_count, len(x_samples)))))
        center_indices = np.arange(center_start, center_stop)
        edge_recess_values = silicon_recess[edge_indices] if len(edge_indices) else np.array([], dtype=float)
        center_recess_values = silicon_recess[center_indices] if len(center_indices) else np.array([], dtype=float)
        edge_oxide_values = oxide_remaining[edge_indices] if len(edge_indices) else np.array([], dtype=float)
        center_oxide_values = oxide_remaining[center_indices] if len(center_indices) else np.array([], dtype=float)
        edge_recess_max = float(np.max(edge_recess_values)) if len(edge_recess_values) else 0.0
        edge_recess_mean = float(np.mean(edge_recess_values)) if len(edge_recess_values) else 0.0
        center_recess_mean = float(np.mean(center_recess_values)) if len(center_recess_values) else 0.0
        center_recess_max = float(np.max(center_recess_values)) if len(center_recess_values) else 0.0
        edge_oxide_min = float(np.min(edge_oxide_values)) if len(edge_oxide_values) else float(np.min(oxide_remaining))
        center_oxide_min = float(np.min(center_oxide_values)) if len(center_oxide_values) else float(np.min(oxide_remaining))
        microtrench_depth_nm = max(0.0, edge_recess_max - center_recess_mean)
        microtrench_edge_to_center_ratio = edge_recess_max / max(center_recess_mean, 1.0e-9)
        local_clear_fraction_edges = float(np.mean(oxide_clear_flags[edge_indices])) if len(edge_indices) else 0.0
        local_clear_fraction_center = float(np.mean(oxide_clear_flags[center_indices])) if len(center_indices) else 0.0
        confidence = float(min(1.0, valid_fraction))
        reason = "ok" if confidence >= 0.8 else "low valid material-surface sample fraction"
        rows.append(
            {
                "process_time_s": float(process_time_s),
                "window_id": str(window["window_id"]),
                "group": str(window.get("group", "unknown")),
                "role": str(window.get("role", "unknown")),
                "left_nm": float(window["left_nm"]),
                "right_nm": float(window["right_nm"]),
                "sample_count": int(len(x_samples)),
                "valid_sample_count": int(valid_count),
                "metric_confidence": confidence,
                "metric_confidence_reason": reason,
                "oxide_remaining_mean_nm": float(np.mean(oxide_remaining)),
                "oxide_remaining_min_nm": float(np.min(oxide_remaining)),
                "oxide_remaining_p05_nm": float(np.quantile(oxide_remaining, 0.05)),
                "oxide_removed_mean_nm": float(max(0.0, oxide_thickness_nm - np.mean(oxide_remaining))),
                "oxide_clear_fraction": float(clear_count / max(1, len(x_samples))),
                "oxide_clear_pct": float(100.0 * clear_count / max(1, len(x_samples))),
                "silicon_recess_mean_nm": float(np.mean(silicon_recess)),
                "silicon_recess_max_nm": float(np.max(silicon_recess)),
                "silicon_recess_edge_mean_nm": edge_recess_mean,
                "silicon_recess_edge_max_nm": edge_recess_max,
                "silicon_recess_center_mean_nm": center_recess_mean,
                "silicon_recess_center_max_nm": center_recess_max,
                "oxide_remaining_edge_min_nm": edge_oxide_min,
                "oxide_remaining_center_min_nm": center_oxide_min,
                "oxide_clear_fraction_edges": local_clear_fraction_edges,
                "oxide_clear_fraction_center": local_clear_fraction_center,
                "microtrench_depth_nm": float(microtrench_depth_nm),
                "microtrench_edge_to_center_ratio": float(microtrench_edge_to_center_ratio),
                "microtrench_confidence": float(confidence if clear_count > 0 else 0.0),
                "microtrench_confidence_reason": reason if clear_count > 0 else "oxide not locally clear; silicon microtrench not observable",
            }
        )

    sample_path = Path(output_samples_path)
    save_dataframe(pd.DataFrame(sample_rows), sample_path)
    return pd.DataFrame(rows)


def _line_interior_x_samples(window: dict[str, Any], x_samples_per_feature: int) -> list[float]:
    sample_count = max(1, int(x_samples_per_feature))
    left_nm = float(window["left_nm"])
    right_nm = float(window["right_nm"])
    width_nm = max(0.0, right_nm - left_nm)
    inset_nm = 0.10 * width_nm if width_nm > 4.0 else 0.0
    interior_left_nm = left_nm + inset_nm
    interior_right_nm = right_nm - inset_nm
    if interior_right_nm <= interior_left_nm:
        return [0.5 * (left_nm + right_nm)]
    return [float(value) for value in np.linspace(interior_left_nm, interior_right_nm, sample_count)]


def _valid_mean(values: list[float]) -> float:
    clean = [float(value) for value in values if not math.isnan(float(value))]
    return float(np.mean(clean)) if clean else float("nan")


def _valid_min(values: list[float]) -> float:
    clean = [float(value) for value in values if not math.isnan(float(value))]
    return float(np.min(clean)) if clean else float("nan")


def _valid_max(values: list[float]) -> float:
    clean = [float(value) for value in values if not math.isnan(float(value))]
    return float(np.max(clean)) if clean else float("nan")


def pcm_mask_observables(
    surface_mesh: Any,
    case_config: dict[str, Any],
    stack_summary: dict[str, Any],
    material_legend: list[dict[str, Any]],
    process_time_s: float,
    output_samples_path: Path | str,
    x_samples_per_feature: int = 9,
) -> pd.DataFrame:
    """Measure SiARC/SOC remaining thickness on protected native line features.

    The measurement is extracted from the native ViennaPS surface mesh. It does
    not force geometry and is intentionally conservative: if a material top
    surface cannot be found at a sample location, the remaining thickness for
    that material is treated as zero for that sample.
    """

    _ = case_config
    ids = material_id_by_label(material_legend)
    required = {"SIARC", "SOC", "OXIDE"}
    missing = sorted(required - set(ids))

    siarc_initial_nm = float(stack_summary["siarc_top_nm"]) - float(stack_summary["soc_top_nm"])
    soc_initial_nm = float(stack_summary["soc_top_nm"]) - float(stack_summary["oxide_top_nm"])

    rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for feature in stack_summary.get("line_windows_nm", []):
        x_samples = _line_interior_x_samples(feature, x_samples_per_feature)
        if missing:
            rows.append(
                {
                    "process_time_s": float(process_time_s),
                    "feature_id": str(feature["feature_id"]),
                    "group": str(feature.get("group", "unknown")),
                    "role": str(feature.get("role", "unknown")),
                    "center_nm": float(feature["center_nm"]),
                    "width_nm": float(feature["width_nm"]),
                    "sample_count": int(len(x_samples)),
                    "valid_siarc_sample_count": 0,
                    "valid_soc_sample_count": 0,
                    "siarc_initial_nm": siarc_initial_nm,
                    "soc_initial_nm": soc_initial_nm,
                    "siarc_remaining_mean_nm": float("nan"),
                    "siarc_remaining_min_nm": float("nan"),
                    "siarc_remaining_max_nm": float("nan"),
                    "soc_remaining_mean_nm": float("nan"),
                    "soc_remaining_min_nm": float("nan"),
                    "soc_remaining_max_nm": float("nan"),
                    "siarc_loss_mean_nm": float("nan"),
                    "soc_loss_mean_nm": float("nan"),
                    "total_mask_loss_mean_nm": float("nan"),
                    "mask_metric_confidence": 0.0,
                    "mask_metric_confidence_reason": f"missing material IDs: {', '.join(missing)}",
                }
            )
            continue

        siarc_top_y = material_top_y_samples(surface_mesh, ids["SIARC"], x_samples)
        soc_top_y = material_top_y_samples(surface_mesh, ids["SOC"], x_samples)
        oxide_top_y = material_top_y_samples(surface_mesh, ids["OXIDE"], x_samples)

        siarc_remaining: list[float] = []
        soc_remaining: list[float] = []
        valid_siarc_count = 0
        valid_soc_count = 0
        for x_nm, siarc_y, soc_y, oxide_y in zip(x_samples, siarc_top_y, soc_top_y, oxide_top_y):
            has_siarc = not math.isnan(float(siarc_y))
            has_soc = not math.isnan(float(soc_y))
            has_oxide = not math.isnan(float(oxide_y))

            siarc_remaining_nm = 0.0
            if has_siarc and has_soc:
                siarc_remaining_nm = max(0.0, float(siarc_y) - float(soc_y))
                valid_siarc_count += 1

            soc_remaining_nm = 0.0
            if has_soc and has_oxide:
                soc_remaining_nm = max(0.0, float(soc_y) - float(oxide_y))
                valid_soc_count += 1

            siarc_remaining.append(float(siarc_remaining_nm))
            soc_remaining.append(float(soc_remaining_nm))
            sample_rows.append(
                {
                    "process_time_s": float(process_time_s),
                    "feature_id": str(feature["feature_id"]),
                    "group": str(feature.get("group", "unknown")),
                    "role": str(feature.get("role", "unknown")),
                    "x_nm": float(x_nm),
                    "siarc_top_y_nm": float(siarc_y) if has_siarc else float("nan"),
                    "soc_top_y_nm": float(soc_y) if has_soc else float("nan"),
                    "oxide_top_y_nm": float(oxide_y) if has_oxide else float("nan"),
                    "siarc_remaining_nm": float(siarc_remaining_nm),
                    "soc_remaining_nm": float(soc_remaining_nm),
                }
            )

        siarc_mean = float(np.mean(siarc_remaining)) if siarc_remaining else float("nan")
        soc_mean = float(np.mean(soc_remaining)) if soc_remaining else float("nan")
        valid_fraction = (valid_siarc_count + valid_soc_count) / max(1, 2 * len(x_samples))
        confidence = float(min(1.0, max(0.0, valid_fraction)))
        reason = "ok" if confidence >= 0.6 else "low valid mask material sample fraction; material may be mostly consumed"
        rows.append(
            {
                "process_time_s": float(process_time_s),
                "feature_id": str(feature["feature_id"]),
                "group": str(feature.get("group", "unknown")),
                "role": str(feature.get("role", "unknown")),
                "center_nm": float(feature["center_nm"]),
                "width_nm": float(feature["width_nm"]),
                "sample_count": int(len(x_samples)),
                "valid_siarc_sample_count": int(valid_siarc_count),
                "valid_soc_sample_count": int(valid_soc_count),
                "siarc_initial_nm": siarc_initial_nm,
                "soc_initial_nm": soc_initial_nm,
                "siarc_remaining_mean_nm": siarc_mean,
                "siarc_remaining_min_nm": _valid_min(siarc_remaining),
                "siarc_remaining_max_nm": _valid_max(siarc_remaining),
                "soc_remaining_mean_nm": soc_mean,
                "soc_remaining_min_nm": _valid_min(soc_remaining),
                "soc_remaining_max_nm": _valid_max(soc_remaining),
                "siarc_loss_mean_nm": float(max(0.0, siarc_initial_nm - siarc_mean)) if not math.isnan(siarc_mean) else float("nan"),
                "soc_loss_mean_nm": float(max(0.0, soc_initial_nm - soc_mean)) if not math.isnan(soc_mean) else float("nan"),
                "total_mask_loss_mean_nm": float(
                    (max(0.0, siarc_initial_nm - siarc_mean) if not math.isnan(siarc_mean) else 0.0)
                    + (max(0.0, soc_initial_nm - soc_mean) if not math.isnan(soc_mean) else 0.0)
                ),
                "mask_metric_confidence": confidence,
                "mask_metric_confidence_reason": reason,
            }
        )

    save_dataframe(pd.DataFrame(sample_rows), output_samples_path)
    return pd.DataFrame(rows)


def _matching_feature(x_nm: float, stack_summary: dict[str, Any]) -> dict[str, Any] | None:
    for feature in stack_summary.get("pcm_features", []):
        if float(feature["left_nm"]) <= x_nm <= float(feature["right_nm"]):
            return feature
    return None


def _matching_window(x_nm: float, stack_summary: dict[str, Any]) -> dict[str, Any] | None:
    for window in stack_summary.get("sample_windows", []):
        if float(window["left_nm"]) <= x_nm <= float(window["right_nm"]):
            return window
    return None


def classify_pcm_flux_samples(samples_df: pd.DataFrame, case_config: dict[str, Any], stack_summary: dict[str, Any]) -> pd.DataFrame:
    if samples_df.empty:
        return samples_df.copy()
    geometry_cfg = case_config["geometry"]
    grid_delta_nm = float(geometry_cfg.get("grid_delta_nm", 4.0))
    substrate_top_nm = float(stack_summary["substrate_top_nm"])
    oxide_top_nm = float(stack_summary["oxide_top_nm"])
    soc_top_nm = float(stack_summary["soc_top_nm"])
    oxide_depth_nm = max(1.0, oxide_top_nm - substrate_top_nm)

    rows: list[dict[str, Any]] = []
    for row in samples_df.itertuples(index=False):
        x_nm = float(getattr(row, "x_nm"))
        y_nm = float(getattr(row, "y_nm"))
        nx = float(getattr(row, "normal_x", 0.0))
        ny = float(getattr(row, "normal_y", 0.0))
        feature = _matching_feature(x_nm, stack_summary)
        window = _matching_window(x_nm, stack_summary)
        region = "unclassified"
        group = "unknown"
        role = "unknown"
        confidence = 0.25
        reason = "no PCM feature/window match"

        if feature is not None:
            group = str(feature.get("group", "unknown"))
            role = str(feature.get("role", "unknown"))
            if y_nm >= soc_top_nm - 2.0 * grid_delta_nm:
                region = "line_top"
                confidence = 0.9
                reason = "inside protected feature and near hardmask top"
            elif abs(nx) > max(abs(ny), 0.35):
                region = "line_sidewall"
                confidence = 0.8
                reason = "inside protected feature x-window with sidewall-like normal"
            else:
                region = "protected_feature"
                confidence = 0.55
                reason = "inside protected feature x-window"
        elif window is not None:
            group = str(window.get("group", "unknown"))
            role = str(window.get("role", "unknown"))
            if y_nm <= substrate_top_nm + 0.20 * oxide_depth_nm:
                region = "field_bottom"
                confidence = 0.85 if abs(ny) >= 0.25 else 0.65
                reason = "inside PCM sample window near substrate/field bottom"
            elif y_nm <= oxide_top_nm - 0.35 * oxide_depth_nm:
                region = "field_wall"
                confidence = 0.7
                reason = "inside PCM sample window below upper oxide field"
            else:
                region = "field_top_or_shoulder"
                confidence = 0.55
                reason = "inside PCM sample window near upper field/shoulder"
        elif y_nm <= substrate_top_nm + 0.20 * oxide_depth_nm:
            region = "open_field_bottom"
            group = "open_field"
            role = "outside_sample_window"
            confidence = 0.45
            reason = "near bottom but outside explicit PCM sample window"

        values = row._asdict()
        values.update(
            {
                "pcm_region": region,
                "pcm_group": group,
                "pcm_role": role,
                "region_confidence": float(confidence),
                "region_confidence_reason": reason,
            }
        )
        rows.append(values)
    return pd.DataFrame(rows)


def summarize_pcm_flux(samples_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if samples_df.empty:
        return pd.DataFrame(rows)
    fields = [field for field in FLUX_FIELDS if field in samples_df.columns]
    for keys, group_df in samples_df.groupby(["pcm_group", "pcm_role", "pcm_region"], dropna=False):
        pcm_group, pcm_role, pcm_region = keys
        for field in fields:
            values = group_df[field].dropna().astype(float)
            if values.empty:
                continue
            rows.append(
                {
                    "pcm_group": str(pcm_group),
                    "pcm_role": str(pcm_role),
                    "pcm_region": str(pcm_region),
                    "field": field,
                    "count": int(values.size),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "std": float(values.std(ddof=0)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "region_confidence_mean": float(group_df["region_confidence"].mean()),
                }
            )
    return pd.DataFrame(rows)


def _summary_mean(summary_df: pd.DataFrame, groups: set[str], regions: set[str], field: str) -> float:
    match = summary_df[
        summary_df["pcm_group"].isin(groups)
        & summary_df["pcm_region"].isin(regions)
        & (summary_df["field"] == field)
    ]
    if match.empty:
        return float("nan")
    weights = match["count"].astype(float)
    return float(np.average(match["mean"].astype(float), weights=weights))


def _summary_mean_preferred_regions(summary_df: pd.DataFrame, groups: set[str], preferred_regions: list[set[str]], field: str) -> float:
    for regions in preferred_regions:
        value = _summary_mean(summary_df, groups, regions, field)
        if value == value:
            return value
    return float("nan")


def _window_mean(window_df: pd.DataFrame, groups: set[str], column: str) -> float:
    if window_df.empty or column not in window_df.columns or "group" not in window_df.columns:
        return float("nan")
    match = window_df[window_df["group"].astype(str).isin(groups)]
    if match.empty:
        return float("nan")
    values = match[column].dropna().astype(float)
    if values.empty:
        return float("nan")
    if "sample_count" in match.columns:
        weights = match.loc[values.index, "sample_count"].astype(float)
        if float(weights.sum()) > 0.0:
            return float(np.average(values, weights=weights))
    return float(values.mean())


def _safe_relative_delta(numerator: float, denominator: float) -> float:
    if numerator == numerator and denominator == denominator and abs(denominator) > 1.0e-9:
        return float(numerator / denominator)
    return float("nan")


def pcm_transport_scores(flux_summary_df: pd.DataFrame, window_df: pd.DataFrame) -> dict[str, Any]:
    dense_groups = {"dense80", "dense120"}
    iso_groups = {"isolated80", "isolated120"}
    semi_groups = {"semi250", "pitch500"}
    transition_groups = {"transition"}
    open_groups = {"open_field"}
    field_region_priority = [
        {"field_bottom", "open_field_bottom"},
        {"field_wall"},
        {"field_top_or_shoulder"},
    ]
    side_regions = {"line_sidewall"}
    groups_all = set(str(group) for group in flux_summary_df["pcm_group"].dropna().unique()) if "pcm_group" in flux_summary_df else set()
    dense_ion = _summary_mean_preferred_regions(flux_summary_df, dense_groups, field_region_priority, "ionEnhancedFlux")
    iso_ion = _summary_mean_preferred_regions(flux_summary_df, iso_groups, field_region_priority, "ionEnhancedFlux")
    bottom_ion = _summary_mean_preferred_regions(flux_summary_df, groups_all, field_region_priority, "ionEnhancedFlux")
    side_ion = _summary_mean(flux_summary_df, groups_all, side_regions, "ionEnhancedFlux")
    dense_poly = _summary_mean_preferred_regions(flux_summary_df, dense_groups, field_region_priority, "polyFlux")
    iso_poly = _summary_mean_preferred_regions(flux_summary_df, iso_groups, field_region_priority, "polyFlux")

    dense_iso_divergence = abs(dense_ion - iso_ion) / max(abs(iso_ion), 1.0e-9) if dense_ion == dense_ion and iso_ion == iso_ion else float("nan")
    polymer_divergence = abs(dense_poly - iso_poly) / max(abs(iso_poly), 1.0e-9) if dense_poly == dense_poly and iso_poly == iso_poly else float("nan")
    bottom_sidewall_ratio = bottom_ion / side_ion if bottom_ion == bottom_ion and side_ion and side_ion == side_ion else float("nan")

    dense_removed = _window_mean(window_df, dense_groups, "oxide_removed_mean_nm")
    dense80_removed = _window_mean(window_df, {"dense80"}, "oxide_removed_mean_nm")
    dense120_removed = _window_mean(window_df, {"dense120"}, "oxide_removed_mean_nm")
    iso_removed = _window_mean(window_df, iso_groups, "oxide_removed_mean_nm")
    semi_removed = _window_mean(window_df, semi_groups, "oxide_removed_mean_nm")
    transition_removed = _window_mean(window_df, transition_groups, "oxide_removed_mean_nm")
    open_removed = _window_mean(window_df, open_groups, "oxide_removed_mean_nm")
    dense_to_iso_delta = iso_removed - dense_removed if dense_removed == dense_removed and iso_removed == iso_removed else float("nan")
    dense_to_open_delta = open_removed - dense_removed if dense_removed == dense_removed and open_removed == open_removed else float("nan")
    dense_to_iso_relative = _safe_relative_delta(dense_to_iso_delta, iso_removed)
    dense_to_open_relative = _safe_relative_delta(dense_to_open_delta, open_removed)
    geometry_loading_divergence_score = float(
        min(
            1.0,
            max(
                0.0,
                dense_to_iso_relative if dense_to_iso_relative == dense_to_iso_relative else 0.0,
                dense_to_open_relative if dense_to_open_relative == dense_to_open_relative else 0.0,
            ),
        )
    )

    metric_confidence = float(window_df["metric_confidence"].mean()) if not window_df.empty else 0.0
    region_confidence = float(flux_summary_df["region_confidence_mean"].mean()) if not flux_summary_df.empty else 0.0
    confidence_score = float(min(metric_confidence, region_confidence))

    signal_terms = [
        min(2.0, dense_iso_divergence) if dense_iso_divergence == dense_iso_divergence else 0.0,
        min(2.0, polymer_divergence) if polymer_divergence == polymer_divergence else 0.0,
        min(2.0, max(0.0, bottom_sidewall_ratio - 1.0) / 5.0) if bottom_sidewall_ratio == bottom_sidewall_ratio else 0.0,
        min(2.0, 2.0 * geometry_loading_divergence_score),
    ]
    signal_score = float(sum(signal_terms) / max(1, len(signal_terms)))
    novelty_score = float(min(1.0, signal_score))
    return {
        "dense_ionEnhanced_bottom_mean": dense_ion,
        "iso_ionEnhanced_bottom_mean": iso_ion,
        "dense_iso_ionEnhanced_divergence": dense_iso_divergence,
        "dense_polyFlux_bottom_mean": dense_poly,
        "iso_polyFlux_bottom_mean": iso_poly,
        "polymer_divergence": polymer_divergence,
        "bottom_to_sidewall_ionEnhanced_ratio": bottom_sidewall_ratio,
        "dense80_oxide_removed_mean_nm": dense80_removed,
        "dense120_oxide_removed_mean_nm": dense120_removed,
        "dense_oxide_removed_mean_nm": dense_removed,
        "semi_oxide_removed_mean_nm": semi_removed,
        "transition_oxide_removed_mean_nm": transition_removed,
        "iso_oxide_removed_mean_nm": iso_removed,
        "open_field_oxide_removed_mean_nm": open_removed,
        "dense_to_iso_oxide_removed_delta_nm": dense_to_iso_delta,
        "dense_to_open_oxide_removed_delta_nm": dense_to_open_delta,
        "dense_to_iso_oxide_removed_relative": dense_to_iso_relative,
        "dense_to_open_oxide_removed_relative": dense_to_open_relative,
        "geometry_loading_divergence_score": geometry_loading_divergence_score,
        "metric_confidence_score": metric_confidence,
        "region_confidence_score": region_confidence,
        "confidence_score": confidence_score,
        "signal_score": signal_score,
        "novelty_score": novelty_score,
    }


def material_lengths_by_label(surface_mesh: Any, material_legend: list[dict[str, Any]]) -> dict[str, float]:
    return mesh_material_line_lengths(surface_mesh, material_legend)


def load_pcm_config(path: Path | str) -> dict[str, Any]:
    return load_yaml(path)
