from __future__ import annotations

import math
from typing import Any

import numpy as np

from io_utils import feature_connected_air_mask, row_open_span_nm
from process_surrogate import compute_process_score


def _feature_depths_nm(geometry: dict[str, Any], air_mask: np.ndarray) -> np.ndarray:
    z_coords = np.asarray(geometry["z_coords_nm"], dtype=float)
    dz_nm = float(geometry["meta"]["grid_delta_nm"])
    depths = np.zeros(air_mask.shape[1], dtype=float)
    for ix in range(air_mask.shape[1]):
        rows = np.where(air_mask[:, ix])[0]
        if len(rows):
            depths[ix] = float(z_coords[int(rows.max())] + dz_nm / 2.0)
    return depths


def _oxide_remaining_nm_by_columns(meta: dict[str, Any], feature_depths_nm: np.ndarray, column_indices: np.ndarray) -> np.ndarray:
    oxide_top_nm = float(meta["oxide_top_nm"])
    silicon_top_nm = float(meta["silicon_top_nm"])
    oxide_thickness_nm = silicon_top_nm - oxide_top_nm
    remaining = np.zeros(len(column_indices), dtype=float)
    for idx, ix in enumerate(column_indices):
        removed = max(0.0, feature_depths_nm[int(ix)] - oxide_top_nm)
        remaining[idx] = min(oxide_thickness_nm, max(0.0, oxide_thickness_nm - removed))
    return remaining


def _mask_remaining_thickness_nm(material_map: np.ndarray, column_indices: np.ndarray, material_id: int, dx_nm: float) -> float:
    if len(column_indices) == 0:
        return 0.0
    thicknesses = [float(np.sum(material_map[:, int(ix)] == material_id)) * dx_nm for ix in column_indices]
    return float(np.mean(thicknesses)) if thicknesses else 0.0


def _opening_bow_nm(geometry: dict[str, Any], air_mask: np.ndarray, top_row: int, bottom_row: int) -> float:
    x_coords = np.asarray(geometry["x_coords_nm"], dtype=float)
    z_coords = np.asarray(geometry["z_coords_nm"], dtype=float)
    dx_nm = float(geometry["meta"]["grid_delta_nm"])
    rows = [row for row in range(top_row, bottom_row + 1) if np.any(air_mask[row])]
    if len(rows) < 3:
        return 0.0

    top_left, top_right, _ = row_open_span_nm(air_mask, x_coords, rows[0], dx_nm)
    bottom_left, bottom_right, _ = row_open_span_nm(air_mask, x_coords, rows[-1], dx_nm)
    top_z = float(z_coords[rows[0]])
    bottom_z = float(z_coords[rows[-1]])
    if abs(bottom_z - top_z) < 1e-9:
        return 0.0

    max_deviation = 0.0
    for row in rows[1:-1]:
        left_x, right_x, _ = row_open_span_nm(air_mask, x_coords, row, dx_nm)
        z_here = float(z_coords[row])
        fraction = (z_here - top_z) / (bottom_z - top_z)
        linear_left = top_left + fraction * (bottom_left - top_left)
        linear_right = top_right + fraction * (bottom_right - top_right)
        max_deviation = max(
            max_deviation,
            abs(left_x - linear_left),
            abs(right_x - linear_right),
        )
    return float(max_deviation)


def _central_feature_rows(material_map: np.ndarray, air_mask: np.ndarray, x_coords: np.ndarray, z_coords: np.ndarray, dx_nm: float) -> list[dict[str, float | int]]:
    center_idx = int(np.argmin(np.abs(x_coords)))
    rows: list[dict[str, float | int]] = []
    for row in range(material_map.shape[0]):
        if material_map[row, center_idx] == 0:
            continue
        left_air = np.where(air_mask[row, :center_idx])[0]
        right_air_rel = np.where(air_mask[row, center_idx + 1 :])[0]
        if len(left_air) == 0 or len(right_air_rel) == 0:
            continue

        left_boundary_idx = int(left_air.max()) + 1
        right_air_idx = int(center_idx + 1 + right_air_rel.min())
        right_boundary_idx = right_air_idx - 1
        if left_boundary_idx > right_boundary_idx:
            continue

        left_edge = float(x_coords[left_boundary_idx] - dx_nm / 2.0)
        right_edge = float(x_coords[right_boundary_idx] + dx_nm / 2.0)
        rows.append(
            {
                "row": row,
                "left_edge_nm": left_edge,
                "right_edge_nm": right_edge,
                "width_nm": right_edge - left_edge,
                "z_nm": float(z_coords[row]),
            }
        )
    return rows


def _line_bow_nm(feature_rows: list[dict[str, float | int]]) -> float:
    if len(feature_rows) < 3:
        return 0.0
    top = feature_rows[0]
    bottom = feature_rows[-1]
    top_z = float(top["z_nm"])
    bottom_z = float(bottom["z_nm"])
    if abs(bottom_z - top_z) < 1e-9:
        return 0.0

    max_deviation = 0.0
    for row in feature_rows[1:-1]:
        z_here = float(row["z_nm"])
        fraction = (z_here - top_z) / (bottom_z - top_z)
        left_linear = float(top["left_edge_nm"]) + fraction * (float(bottom["left_edge_nm"]) - float(top["left_edge_nm"]))
        right_linear = float(top["right_edge_nm"]) + fraction * (float(bottom["right_edge_nm"]) - float(top["right_edge_nm"]))
        max_deviation = max(
            max_deviation,
            abs(float(row["left_edge_nm"]) - left_linear),
            abs(float(row["right_edge_nm"]) - right_linear),
        )
    return float(max_deviation)


def _compute_opening_metrics(
    initial_geometry: dict[str, Any],
    final_geometry: dict[str, Any],
    plasma: dict[str, float],
    coeffs: dict[str, Any],
) -> dict[str, float]:
    meta = final_geometry["meta"]
    x_coords = np.asarray(final_geometry["x_coords_nm"], dtype=float)
    material_map = np.asarray(final_geometry["material_map"], dtype=int)
    dx_nm = float(meta["grid_delta_nm"])

    air_mask = feature_connected_air_mask(final_geometry)
    feature_depths_nm = _feature_depths_nm(final_geometry, air_mask)
    center_idx = int(np.argmin(np.abs(x_coords)))

    open_cols = np.where(np.abs(x_coords) <= meta["open_cd_nm"] / 2.0 + dx_nm / 2.0)[0]
    oxide_remaining_nm = _oxide_remaining_nm_by_columns(meta, feature_depths_nm, open_cols)
    oxide_remaining_min_nm = float(oxide_remaining_nm.min()) if len(oxide_remaining_nm) else float(meta["oxide_nm"])
    oxide_clear_pct = 100.0 * float(np.mean(oxide_remaining_nm <= 2.0)) if len(oxide_remaining_nm) else 0.0

    center_depth_nm = float(feature_depths_nm[center_idx])
    top_measure_row = min(material_map.shape[0] - 1, max(0, int(round(min(20.0, meta["mask_total_nm"] - dx_nm) / dx_nm))))
    top_cd_nm = row_open_span_nm(air_mask, x_coords, top_measure_row, dx_nm)[2]
    if top_cd_nm <= 0.0:
        rows_with_open = np.where(np.any(air_mask, axis=1))[0]
        if len(rows_with_open):
            top_measure_row = int(rows_with_open.min())
            top_cd_nm = row_open_span_nm(air_mask, x_coords, top_measure_row, dx_nm)[2]
    interface_row = min(material_map.shape[0] - 1, max(0, int(round(meta["silicon_top_nm"] / dx_nm)) - 1))
    bottom_cd_nm = row_open_span_nm(air_mask, x_coords, interface_row, dx_nm)[2]
    if bottom_cd_nm <= 0.0:
        rows_with_open = np.where(np.any(air_mask, axis=1))[0]
        if len(rows_with_open):
            interface_row = int(rows_with_open.max())
            bottom_cd_nm = row_open_span_nm(air_mask, x_coords, interface_row, dx_nm)[2]
    cd_bias_nm = float(bottom_cd_nm - meta["target_open_cd_nm"])

    active_depth_nm = max(dx_nm, center_depth_nm - meta["mask_total_nm"])
    angle_from_vertical_deg = math.degrees(math.atan((top_cd_nm - bottom_cd_nm) / max(2.0 * active_depth_nm, dx_nm)))
    sidewall_angle_deg = float(90.0 - angle_from_vertical_deg)
    bow_nm = _opening_bow_nm(final_geometry, air_mask, top_measure_row, interface_row)

    mask_columns = np.where(np.abs(x_coords) > meta["open_cd_nm"] / 2.0 + dx_nm / 2.0)[0]
    siarc_remaining_nm = _mask_remaining_thickness_nm(material_map, mask_columns, 1, dx_nm)
    soc_remaining_nm = _mask_remaining_thickness_nm(material_map, mask_columns, 2, dx_nm)
    siarc_loss_nm = max(0.0, float(initial_geometry["meta"]["siarc_nm"]) - siarc_remaining_nm)
    soc_loss_nm = max(0.0, float(initial_geometry["meta"]["soc_nm"]) - soc_remaining_nm)

    oxide_removed_avg_nm = float(meta["oxide_nm"] - np.mean(oxide_remaining_nm)) if len(oxide_remaining_nm) else 0.0
    total_mask_loss_nm = siarc_loss_nm + soc_loss_nm
    oxide_to_mask_selectivity = oxide_removed_avg_nm / total_mask_loss_nm if total_mask_loss_nm > 1e-9 else 999.0

    silicon_recess_by_column_nm = np.maximum(0.0, feature_depths_nm - float(meta["silicon_top_nm"]))
    silicon_recess_center_nm = float(silicon_recess_by_column_nm[center_idx])
    silicon_recess_max_nm = float(silicon_recess_by_column_nm.max())

    interface_open_indices = np.where(air_mask[interface_row])[0]
    if len(interface_open_indices) >= 2:
        edge_indices = np.unique(
            np.concatenate((interface_open_indices[: min(3, len(interface_open_indices))], interface_open_indices[-min(3, len(interface_open_indices)) :]))
        )
        edge_recess_nm = float(np.max(silicon_recess_by_column_nm[edge_indices]))
    else:
        edge_recess_nm = silicon_recess_center_nm
    microtrench_score = max(0.0, edge_recess_nm - silicon_recess_center_nm)

    aspect_ratio = active_depth_nm / max(bottom_cd_nm, dx_nm)
    charging_risk_score = float(plasma["charging_risk_base"]) * (1.0 + 0.25 * aspect_ratio)
    gouge_risk_score = float(plasma["gouge_risk_base"]) * 5.0 + silicon_recess_max_nm / 10.0

    metrics = {
        "oxide_remaining_min_nm": float(oxide_remaining_min_nm),
        "oxide_clear_pct": float(oxide_clear_pct),
        "center_depth_nm": float(center_depth_nm),
        "bottom_cd_nm": float(bottom_cd_nm),
        "top_cd_nm": float(top_cd_nm),
        "cd_bias_nm": float(cd_bias_nm),
        "sidewall_angle_deg": float(sidewall_angle_deg),
        "bow_nm": float(bow_nm),
        "SiARC_loss_nm": float(siarc_loss_nm),
        "SOC_loss_nm": float(soc_loss_nm),
        "oxide_to_mask_selectivity": float(oxide_to_mask_selectivity),
        "silicon_recess_center_nm": float(silicon_recess_center_nm),
        "silicon_recess_max_nm": float(silicon_recess_max_nm),
        "microtrench_score": float(microtrench_score),
        "charging_risk_score": float(charging_risk_score),
        "gouge_risk_score": float(gouge_risk_score),
        "oxide_removed_avg_nm": float(oxide_removed_avg_nm),
        "aspect_ratio_proxy": float(aspect_ratio),
    }
    return metrics


def _compute_isolated_line_metrics(
    initial_geometry: dict[str, Any],
    final_geometry: dict[str, Any],
    plasma: dict[str, float],
    coeffs: dict[str, Any],
) -> dict[str, float]:
    _ = coeffs
    meta = final_geometry["meta"]
    x_coords = np.asarray(final_geometry["x_coords_nm"], dtype=float)
    z_coords = np.asarray(final_geometry["z_coords_nm"], dtype=float)
    material_map = np.asarray(final_geometry["material_map"], dtype=int)
    dx_nm = float(meta["grid_delta_nm"])
    center_idx = int(np.argmin(np.abs(x_coords)))

    air_mask = feature_connected_air_mask(final_geometry)
    feature_depths_nm = _feature_depths_nm(final_geometry, air_mask)

    feature_half_width = float(meta["feature_width_nm"]) / 2.0
    pitch_half_width = float(meta.get("pitch_nm", meta["domain_width_nm"])) / 2.0
    feature_columns = np.where(np.abs(x_coords) <= feature_half_width + dx_nm / 2.0)[0]
    field_columns = np.where(
        (np.abs(x_coords) > feature_half_width + dx_nm / 2.0)
        & (np.abs(x_coords) <= pitch_half_width + dx_nm / 2.0)
        & (np.any(air_mask, axis=0))
    )[0]
    if len(field_columns) == 0:
        field_columns = np.where(
            (np.abs(x_coords) > feature_half_width + dx_nm / 2.0)
            & (np.abs(x_coords) <= pitch_half_width + dx_nm / 2.0)
        )[0]

    oxide_remaining_nm = _oxide_remaining_nm_by_columns(meta, feature_depths_nm, field_columns)
    oxide_remaining_min_nm = float(oxide_remaining_nm.min()) if len(oxide_remaining_nm) else float(meta["oxide_nm"])
    oxide_clear_pct = 100.0 * float(np.mean(oxide_remaining_nm <= 2.0)) if len(oxide_remaining_nm) else 0.0
    oxide_removed_avg_nm = float(meta["oxide_nm"] - np.mean(oxide_remaining_nm)) if len(oxide_remaining_nm) else 0.0

    feature_rows = _central_feature_rows(material_map, air_mask, x_coords, z_coords, dx_nm)
    if feature_rows:
        top_cd_nm = float(feature_rows[0]["width_nm"])
        bottom_cd_nm = float(feature_rows[-1]["width_nm"])
        feature_height_nm = max(dx_nm, float(feature_rows[-1]["z_nm"]) - float(feature_rows[0]["z_nm"]) + dx_nm)
        angle_from_vertical_deg = math.degrees(math.atan((bottom_cd_nm - top_cd_nm) / max(2.0 * feature_height_nm, dx_nm)))
        sidewall_angle_deg = float(90.0 - angle_from_vertical_deg)
        bow_nm = _line_bow_nm(feature_rows)
        aspect_ratio = feature_height_nm / max(bottom_cd_nm, dx_nm)
    else:
        top_cd_nm = float(meta["feature_width_nm"])
        bottom_cd_nm = float(meta["feature_width_nm"])
        sidewall_angle_deg = 90.0
        bow_nm = 0.0
        aspect_ratio = 0.0

    cd_bias_nm = float(bottom_cd_nm - float(meta["feature_width_nm"]))

    siarc_remaining_nm = _mask_remaining_thickness_nm(material_map, feature_columns, 1, dx_nm)
    soc_remaining_nm = _mask_remaining_thickness_nm(material_map, feature_columns, 2, dx_nm)
    siarc_loss_nm = max(0.0, float(initial_geometry["meta"]["siarc_nm"]) - siarc_remaining_nm)
    soc_loss_nm = max(0.0, float(initial_geometry["meta"]["soc_nm"]) - soc_remaining_nm)

    total_mask_loss_nm = siarc_loss_nm + soc_loss_nm
    oxide_to_mask_selectivity = oxide_removed_avg_nm / total_mask_loss_nm if total_mask_loss_nm > 1e-9 else 999.0

    field_silicon_recess_nm = np.maximum(0.0, feature_depths_nm[field_columns] - float(meta["silicon_top_nm"])) if len(field_columns) else np.array([], dtype=float)
    silicon_recess_center_nm = float(np.mean(field_silicon_recess_nm)) if len(field_silicon_recess_nm) else 0.0
    silicon_recess_max_nm = float(np.max(field_silicon_recess_nm)) if len(field_silicon_recess_nm) else 0.0

    left_feature_edge = float(feature_columns.min()) if len(feature_columns) else float(center_idx)
    right_feature_edge = float(feature_columns.max()) if len(feature_columns) else float(center_idx)
    near_edge_field_columns = np.unique(
        np.concatenate(
            (
                np.where((field_columns < left_feature_edge))[0][-3:] if len(field_columns) else np.array([], dtype=int),
                np.where((field_columns > right_feature_edge))[0][:3] if len(field_columns) else np.array([], dtype=int),
            )
        )
    )
    if len(near_edge_field_columns):
        edge_field_absolute_columns = field_columns[near_edge_field_columns]
        edge_recess_nm = float(np.max(np.maximum(0.0, feature_depths_nm[edge_field_absolute_columns] - float(meta["silicon_top_nm"]))))
    else:
        edge_recess_nm = silicon_recess_center_nm
    microtrench_score = max(0.0, edge_recess_nm - silicon_recess_center_nm)

    center_depth_nm = float(feature_depths_nm[center_idx])
    charging_risk_score = float(plasma["charging_risk_base"]) * (1.0 + 0.25 * aspect_ratio)
    gouge_risk_score = float(plasma["gouge_risk_base"]) * 5.0 + silicon_recess_max_nm / 10.0

    metrics = {
        "oxide_remaining_min_nm": float(oxide_remaining_min_nm),
        "oxide_clear_pct": float(oxide_clear_pct),
        "center_depth_nm": float(center_depth_nm),
        "bottom_cd_nm": float(bottom_cd_nm),
        "top_cd_nm": float(top_cd_nm),
        "cd_bias_nm": float(cd_bias_nm),
        "sidewall_angle_deg": float(sidewall_angle_deg),
        "bow_nm": float(bow_nm),
        "SiARC_loss_nm": float(siarc_loss_nm),
        "SOC_loss_nm": float(soc_loss_nm),
        "oxide_to_mask_selectivity": float(oxide_to_mask_selectivity),
        "silicon_recess_center_nm": float(silicon_recess_center_nm),
        "silicon_recess_max_nm": float(silicon_recess_max_nm),
        "microtrench_score": float(microtrench_score),
        "charging_risk_score": float(charging_risk_score),
        "gouge_risk_score": float(gouge_risk_score),
        "oxide_removed_avg_nm": float(oxide_removed_avg_nm),
        "aspect_ratio_proxy": float(aspect_ratio),
    }
    return metrics


def compute_profile_metrics(
    initial_geometry: dict[str, Any],
    final_geometry: dict[str, Any],
    recipe: dict[str, float],
    plasma: dict[str, float],
    coeffs: dict[str, Any],
) -> dict[str, float]:
    _ = recipe
    pattern_style = str(final_geometry["meta"].get("pattern_style", "line_opening")).strip().lower()

    if pattern_style == "isolated_line":
        metrics = _compute_isolated_line_metrics(initial_geometry, final_geometry, plasma, coeffs)
    else:
        metrics = _compute_opening_metrics(initial_geometry, final_geometry, plasma, coeffs)

    metrics["process_score"] = float(compute_process_score(metrics, coeffs))
    return metrics
