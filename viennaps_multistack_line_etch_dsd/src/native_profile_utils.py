from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from io_utils import save_dataframe, write_text, write_yaml


def surface_material_ids(mesh: Any) -> list[int]:
    cell_data = mesh.getCellData()
    if cell_data.getScalarDataSize() == 0:
        return []
    label = str(cell_data.getScalarDataLabel(0))
    if label != "MaterialIds":
        return []
    return [int(round(value)) for value in cell_data.getScalarData(0)]


def mesh_polyline_points(mesh: Any) -> list[tuple[float, float, float]]:
    nodes = mesh.getNodes()
    lines = mesh.getLines()
    if not nodes or not lines:
        return []

    adjacency: dict[int, list[int]] = {int(index): [] for index in range(len(nodes))}
    for start_node, end_node in lines:
        start_idx = int(start_node)
        end_idx = int(end_node)
        adjacency[start_idx].append(end_idx)
        adjacency[end_idx].append(start_idx)

    endpoints = [node_id for node_id, neighbors in adjacency.items() if len(neighbors) == 1]
    if endpoints:
        start = min(endpoints, key=lambda node_id: (float(nodes[node_id][0]), float(nodes[node_id][1])))
    else:
        start = min(range(len(nodes)), key=lambda node_id: (float(nodes[node_id][0]), float(nodes[node_id][1])))

    ordered_node_ids = [start]
    previous = None
    current = start
    visited_edges: set[tuple[int, int]] = set()

    while True:
        next_candidates = []
        for neighbor in adjacency[current]:
            edge_key = tuple(sorted((current, neighbor)))
            if edge_key in visited_edges:
                continue
            next_candidates.append(neighbor)
        if not next_candidates:
            break

        if previous is not None and len(next_candidates) > 1:
            preferred = [candidate for candidate in next_candidates if candidate != previous]
            if preferred:
                next_candidates = preferred

        next_node = min(next_candidates, key=lambda node_id: (float(nodes[node_id][0]), float(nodes[node_id][1])))
        visited_edges.add(tuple(sorted((current, next_node))))
        ordered_node_ids.append(next_node)
        previous, current = current, next_node

    return [
        (float(nodes[node_id][0]), float(nodes[node_id][1]), float(nodes[node_id][2]))
        for node_id in ordered_node_ids
    ]


def mesh_profile_dataframe(mesh: Any, reference_top_nm: float) -> pd.DataFrame:
    ordered_points = mesh_polyline_points(mesh)
    rows = []
    for point_order, (x_nm, y_nm, z_nm) in enumerate(ordered_points):
        rows.append(
            {
                "point_order": int(point_order),
                "x_nm": float(x_nm),
                "y_nm": float(y_nm),
                "mesh_z_nm": float(z_nm),
                "z_nm": float(reference_top_nm - y_nm),
            }
        )
    return pd.DataFrame(rows)


def save_mesh_profile_csv(mesh: Any, output_path: Path | str, reference_top_nm: float) -> pd.DataFrame:
    df = mesh_profile_dataframe(mesh, reference_top_nm=reference_top_nm)
    save_dataframe(df, output_path)
    return df


def _line_centers_nm(geometry_cfg: dict[str, Any]) -> list[float]:
    if "line_centers_nm" in geometry_cfg:
        return [float(center_nm) for center_nm in geometry_cfg["line_centers_nm"]]

    line_count = int(geometry_cfg.get("line_count", 1))
    line_pitch_nm = float(geometry_cfg.get("line_pitch_nm", geometry_cfg["domain_width_nm"]))
    line_center_nm = float(geometry_cfg.get("line_center_nm", 0.0))
    start_center_nm = line_center_nm - 0.5 * line_pitch_nm * float(line_count - 1)
    return [start_center_nm + float(index) * line_pitch_nm for index in range(line_count)]


def _field_sample_windows(geometry_cfg: dict[str, Any]) -> list[tuple[float, float]]:
    line_centers = _line_centers_nm(geometry_cfg)
    line_width_nm = float(geometry_cfg["line_width_nm"])
    half_width = 0.5 * line_width_nm
    margin_nm = float(geometry_cfg.get("field_sampling_margin_nm", 10.0))
    focus_center = line_centers[len(line_centers) // 2]

    windows: list[tuple[float, float]] = []
    line_index = line_centers.index(focus_center)
    if line_index > 0:
        left_neighbor = line_centers[line_index - 1]
        windows.append((left_neighbor + half_width + margin_nm, focus_center - half_width - margin_nm))
    if line_index < len(line_centers) - 1:
        right_neighbor = line_centers[line_index + 1]
        windows.append((focus_center + half_width + margin_nm, right_neighbor - half_width - margin_nm))
    return windows


def _ordered_component_df(
    nodes: list[Any],
    component_line_pairs: list[tuple[int, int]],
    component_id: int,
    reference_top_nm: float,
) -> pd.DataFrame:
    adjacency: dict[int, list[int]] = {}
    for start_node, end_node in component_line_pairs:
        adjacency.setdefault(int(start_node), []).append(int(end_node))
        adjacency.setdefault(int(end_node), []).append(int(start_node))
    if not adjacency:
        return pd.DataFrame(columns=["component_id", "point_order", "x_nm", "y_nm", "mesh_z_nm", "z_nm"])

    endpoints = [node_id for node_id, neighbors in adjacency.items() if len(neighbors) == 1]
    if endpoints:
        start = min(endpoints, key=lambda node_id: (float(nodes[node_id][0]), float(nodes[node_id][1])))
    else:
        start = min(adjacency, key=lambda node_id: (float(nodes[node_id][0]), float(nodes[node_id][1])))

    ordered_node_ids = [start]
    previous = None
    current = start
    visited_edges: set[tuple[int, int]] = set()

    while True:
        next_candidates = []
        for neighbor in adjacency[current]:
            edge_key = tuple(sorted((current, neighbor)))
            if edge_key in visited_edges:
                continue
            next_candidates.append(neighbor)
        if not next_candidates:
            break

        if previous is not None and len(next_candidates) > 1:
            preferred = [candidate for candidate in next_candidates if candidate != previous]
            if preferred:
                next_candidates = preferred

        next_node = min(next_candidates, key=lambda node_id: (float(nodes[node_id][0]), float(nodes[node_id][1])))
        visited_edges.add(tuple(sorted((current, next_node))))
        ordered_node_ids.append(next_node)
        previous, current = current, next_node

    rows = []
    for point_order, node_id in enumerate(ordered_node_ids):
        node = nodes[node_id]
        x_nm = float(node[0])
        y_nm = float(node[1])
        mesh_z_nm = float(node[2])
        rows.append(
            {
                "component_id": int(component_id),
                "point_order": int(point_order),
                "x_nm": x_nm,
                "y_nm": y_nm,
                "mesh_z_nm": mesh_z_nm,
                "z_nm": float(reference_top_nm - y_nm),
            }
        )
    return pd.DataFrame(rows)


def _material_component_tables(mesh: Any, target_material_id: int, reference_top_nm: float) -> list[pd.DataFrame]:
    nodes = mesh.getNodes()
    lines = mesh.getLines()
    material_ids = surface_material_ids(mesh)
    if not nodes or not lines or not material_ids:
        return []

    line_pairs = [
        (int(lines[line_id][0]), int(lines[line_id][1]))
        for line_id, material_id in enumerate(material_ids)
        if int(material_id) == int(target_material_id)
    ]
    if not line_pairs:
        return []

    node_to_neighbors: dict[int, list[int]] = {}
    edge_lookup: dict[tuple[int, int], tuple[int, int]] = {}
    for start_node, end_node in line_pairs:
        node_to_neighbors.setdefault(start_node, []).append(end_node)
        node_to_neighbors.setdefault(end_node, []).append(start_node)
        edge_lookup[tuple(sorted((start_node, end_node)))] = (start_node, end_node)

    seen_nodes: set[int] = set()
    components: list[pd.DataFrame] = []
    component_id = 0
    for seed_node in node_to_neighbors:
        if seed_node in seen_nodes:
            continue

        stack = [seed_node]
        component_nodes: set[int] = set()
        component_edges: set[tuple[int, int]] = set()
        seen_nodes.add(seed_node)

        while stack:
            current = stack.pop()
            component_nodes.add(current)
            for neighbor in node_to_neighbors[current]:
                component_edges.add(tuple(sorted((current, neighbor))))
                if neighbor not in seen_nodes:
                    seen_nodes.add(neighbor)
                    stack.append(neighbor)

        component_line_pairs = [edge_lookup[edge_key] for edge_key in sorted(component_edges)]
        component_df = _ordered_component_df(
            nodes=nodes,
            component_line_pairs=component_line_pairs,
            component_id=component_id,
            reference_top_nm=reference_top_nm,
        )
        if not component_df.empty:
            components.append(component_df)
            component_id += 1

    return components


def _component_surface_y_at_x(component_df: pd.DataFrame, x_nm: float) -> float:
    if component_df.empty:
        return float("nan")

    ordered = component_df.sort_values("point_order").reset_index(drop=True)
    candidates: list[float] = []
    for idx in range(len(ordered) - 1):
        x0 = float(ordered.loc[idx, "x_nm"])
        y0 = float(ordered.loc[idx, "y_nm"])
        x1 = float(ordered.loc[idx + 1, "x_nm"])
        y1 = float(ordered.loc[idx + 1, "y_nm"])

        x_min = min(x0, x1)
        x_max = max(x0, x1)
        if x_nm < x_min - 1.0e-9 or x_nm > x_max + 1.0e-9:
            continue

        if abs(x1 - x0) < 1.0e-9:
            candidates.append(max(y0, y1))
            continue

        fraction = (x_nm - x0) / (x1 - x0)
        if fraction < -1.0e-9 or fraction > 1.0 + 1.0e-9:
            continue
        candidates.append(float(y0 + fraction * (y1 - y0)))

    return max(candidates) if candidates else float("nan")


def _component_surface_x_at_y(component_df: pd.DataFrame, y_nm: float, choose: str) -> float:
    if component_df.empty:
        return float("nan")

    ordered = component_df.sort_values("point_order").reset_index(drop=True)
    candidates: list[float] = []
    for idx in range(len(ordered) - 1):
        x0 = float(ordered.loc[idx, "x_nm"])
        y0 = float(ordered.loc[idx, "y_nm"])
        x1 = float(ordered.loc[idx + 1, "x_nm"])
        y1 = float(ordered.loc[idx + 1, "y_nm"])

        y_min = min(y0, y1)
        y_max = max(y0, y1)
        if y_nm < y_min - 1.0e-9 or y_nm > y_max + 1.0e-9:
            continue

        if abs(y1 - y0) < 1.0e-9:
            candidates.extend([x0, x1])
            continue

        fraction = (y_nm - y0) / (y1 - y0)
        if fraction < -1.0e-9 or fraction > 1.0 + 1.0e-9:
            continue
        candidates.append(float(x0 + fraction * (x1 - x0)))

    if not candidates:
        return float("nan")
    return max(candidates) if choose == "max" else min(candidates)


def _component_registry(components: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for component_df in components:
        rows.append(
            {
                "component_id": int(component_df["component_id"].iloc[0]),
                "point_count": int(len(component_df)),
                "x_min_nm": float(component_df["x_nm"].min()),
                "x_max_nm": float(component_df["x_nm"].max()),
                "y_min_nm": float(component_df["y_nm"].min()),
                "y_max_nm": float(component_df["y_nm"].max()),
                "z_min_nm": float(component_df["z_nm"].min()),
                "z_max_nm": float(component_df["z_nm"].max()),
            }
        )
    return pd.DataFrame(rows).sort_values(["x_min_nm", "x_max_nm"]).reset_index(drop=True)


def _select_focus_components(
    components: list[pd.DataFrame],
    geometry_cfg: dict[str, Any],
    stack_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not components:
        raise ValueError("No target-material surface components were found for native profile extraction.")

    focus_center_nm = _line_centers_nm(geometry_cfg)[len(_line_centers_nm(geometry_cfg)) // 2]
    half_width_nm = 0.5 * float(geometry_cfg["line_width_nm"])
    line_left_nm = focus_center_nm - half_width_nm
    line_right_nm = focus_center_nm + half_width_nm
    oxide_top_y_nm = float(stack_cfg["silicon_buffer_nm"]) + float(stack_cfg["oxide_nm"])

    top_candidates = [
        component_df
        for component_df in components
        if float(component_df["x_nm"].min()) <= focus_center_nm <= float(component_df["x_nm"].max())
    ]
    if not top_candidates:
        raise ValueError("Could not identify the central line-top component in the native oxide surface.")

    top_component = min(
        top_candidates,
        key=lambda component_df: (
            abs(float(component_df["y_nm"].mean()) - oxide_top_y_nm),
            abs(0.5 * (float(component_df["x_nm"].min()) + float(component_df["x_nm"].max())) - focus_center_nm),
        ),
    )

    top_component_id = int(top_component["component_id"].iloc[0])
    side_candidates = [
        component_df for component_df in components if int(component_df["component_id"].iloc[0]) != top_component_id
    ]
    left_candidates = [component_df for component_df in side_candidates if float(component_df["x_nm"].max()) < focus_center_nm]
    right_candidates = [component_df for component_df in side_candidates if float(component_df["x_nm"].min()) > focus_center_nm]
    if not left_candidates or not right_candidates:
        raise ValueError("Could not identify the exposed field components adjacent to the focus line.")

    left_component = max(left_candidates, key=lambda component_df: float(component_df["x_nm"].max()))
    right_component = min(right_candidates, key=lambda component_df: float(component_df["x_nm"].min()))
    return left_component, top_component, right_component


def _profile_from_components(
    left_component: pd.DataFrame,
    top_component: pd.DataFrame,
    right_component: pd.DataFrame,
) -> pd.DataFrame:
    ordered = []
    point_order = 0
    for component_df in [left_component, top_component, right_component]:
        local = component_df.sort_values("point_order").reset_index(drop=True).copy()
        for _, row in local.iterrows():
            ordered.append(
                {
                    "point_order": int(point_order),
                    "x_nm": float(row["x_nm"]),
                    "y_nm": float(row["y_nm"]),
                    "mesh_z_nm": float(row["mesh_z_nm"]),
                    "z_nm": float(row["z_nm"]),
                }
            )
            point_order += 1
    return pd.DataFrame(ordered)


def _component_sidewall_points(
    component_df: pd.DataFrame,
    y_min_nm: float,
    y_max_nm: float,
    x_min_nm: float,
    x_max_nm: float,
) -> pd.DataFrame:
    return component_df.loc[
        (component_df["y_nm"] >= y_min_nm - 1.0e-9)
        & (component_df["y_nm"] <= y_max_nm + 1.0e-9)
        & (component_df["x_nm"] >= x_min_nm - 1.0e-9)
        & (component_df["x_nm"] <= x_max_nm + 1.0e-9)
    ].copy().sort_values("y_nm")


def _bow_against_linear_sidewall(
    shoulder_df: pd.DataFrame,
    top_x_nm: float,
    top_y_nm: float,
    edge_x_nm: float,
    edge_y_nm: float,
) -> float:
    if shoulder_df.empty or abs(top_y_nm - edge_y_nm) < 1.0e-9:
        return 0.0

    max_deviation = 0.0
    for _, row in shoulder_df.iterrows():
        y_nm = float(row["y_nm"])
        fraction = (top_y_nm - y_nm) / (top_y_nm - edge_y_nm)
        fraction = max(0.0, min(1.0, fraction))
        x_linear_nm = top_x_nm + fraction * (edge_x_nm - top_x_nm)
        max_deviation = max(max_deviation, abs(float(row["x_nm"]) - x_linear_nm))
    return float(max_deviation)


def measure_oxide_line_profile(
    surface_mesh: Any,
    geometry_cfg: dict[str, Any],
    stack_cfg: dict[str, Any],
    process_cfg: dict[str, Any],
    provenance: dict[str, Any],
    oxide_material_id: int,
    output_profile_path: Path | str,
    output_components_path: Path | str | None = None,
) -> dict[str, float | str | bool]:
    substrate_top_y_nm = float(stack_cfg["silicon_buffer_nm"])
    oxide_thickness_nm = float(stack_cfg["oxide_nm"])
    oxide_top_y_nm = substrate_top_y_nm + oxide_thickness_nm
    line_width_nominal_nm = float(geometry_cfg["line_width_nm"])
    line_half_width_nm = 0.5 * line_width_nominal_nm
    focus_center_nm = _line_centers_nm(geometry_cfg)[len(_line_centers_nm(geometry_cfg)) // 2]
    line_left_nm = focus_center_nm - line_half_width_nm
    line_right_nm = focus_center_nm + line_half_width_nm
    reference_top_nm = oxide_top_y_nm

    components = _material_component_tables(surface_mesh, target_material_id=oxide_material_id, reference_top_nm=reference_top_nm)
    if not components:
        raise ValueError("No oxide surface components were found in the native surface mesh.")

    if output_components_path is not None:
        save_dataframe(_component_registry(components), output_components_path)

    left_component, top_component, right_component = _select_focus_components(components, geometry_cfg, stack_cfg)
    profile_df = _profile_from_components(left_component, top_component, right_component)
    save_dataframe(profile_df, output_profile_path)

    left_edge = left_component.sort_values("x_nm").iloc[-1]
    right_edge = right_component.sort_values("x_nm").iloc[0]
    left_edge_x_nm = float(left_edge["x_nm"])
    left_edge_y_nm = float(left_edge["y_nm"])
    right_edge_x_nm = float(right_edge["x_nm"])
    right_edge_y_nm = float(right_edge["y_nm"])
    line_top_y_nm = float(top_component["y_nm"].mean())

    field_samples: list[float] = []
    windows = _field_sample_windows(geometry_cfg)
    for start_x_nm, end_x_nm in windows:
        if end_x_nm <= start_x_nm:
            continue
        x_grid = np.linspace(start_x_nm, end_x_nm, 51)
        component_df = left_component if end_x_nm <= focus_center_nm else right_component
        for x_nm in x_grid:
            y_nm = _component_surface_y_at_x(component_df, float(x_nm))
            if not math.isnan(y_nm):
                field_samples.append(float(y_nm))

    if not field_samples:
        raise ValueError("Could not sample exposed field oxide surface from the native surface mesh.")

    field_surface_y_nm = float(np.mean(field_samples))
    field_surface_min_y_nm = float(np.min(field_samples))
    field_oxide_remaining_nm = max(0.0, field_surface_y_nm - substrate_top_y_nm)
    oxide_removed_avg_nm = max(0.0, oxide_top_y_nm - field_surface_y_nm)
    silicon_field_recess_nm = max(0.0, substrate_top_y_nm - field_surface_min_y_nm)

    left_base_x_nm = _component_surface_x_at_y(left_component, field_surface_y_nm, choose="max")
    right_base_x_nm = _component_surface_x_at_y(right_component, field_surface_y_nm, choose="min")
    if math.isnan(left_base_x_nm):
        left_base_x_nm = left_edge_x_nm
    if math.isnan(right_base_x_nm):
        right_base_x_nm = right_edge_x_nm

    bottom_width_fraction = float(process_cfg.get("bottom_width_fraction_of_depth", 0.85))
    bottom_width_fraction = max(0.05, min(0.98, bottom_width_fraction))
    bottom_width_eval_y_nm = float(line_top_y_nm - bottom_width_fraction * (line_top_y_nm - field_surface_y_nm))
    left_bottom_x_nm = _component_surface_x_at_y(left_component, bottom_width_eval_y_nm, choose="max")
    right_bottom_x_nm = _component_surface_x_at_y(right_component, bottom_width_eval_y_nm, choose="min")
    if math.isnan(left_bottom_x_nm):
        left_bottom_x_nm = left_base_x_nm
    if math.isnan(right_bottom_x_nm):
        right_bottom_x_nm = right_base_x_nm

    top_component_width_nm = float(top_component["x_nm"].max() - top_component["x_nm"].min())
    line_width_bottom_nm = float(right_bottom_x_nm - left_bottom_x_nm)
    line_width_field_floor_nm = float(right_base_x_nm - left_base_x_nm)
    line_edge_undercut_nm = max(0.0, 0.5 * (line_width_nominal_nm - line_width_bottom_nm))
    shoulder_height_nm = max(1.0e-9, line_top_y_nm - bottom_width_eval_y_nm)
    sidewall_angle_deg = float(90.0 - math.degrees(math.atan(abs(line_width_nominal_nm - line_width_bottom_nm) / (2.0 * shoulder_height_nm))))

    left_shoulder = _component_sidewall_points(
        left_component,
        y_min_nm=bottom_width_eval_y_nm,
        y_max_nm=line_top_y_nm,
        x_min_nm=left_bottom_x_nm,
        x_max_nm=line_left_nm,
    )
    right_shoulder = _component_sidewall_points(
        right_component,
        y_min_nm=bottom_width_eval_y_nm,
        y_max_nm=line_top_y_nm,
        x_min_nm=line_right_nm,
        x_max_nm=right_bottom_x_nm,
    )
    left_bow_nm = _bow_against_linear_sidewall(left_shoulder, line_left_nm, line_top_y_nm, left_bottom_x_nm, bottom_width_eval_y_nm)
    right_bow_nm = _bow_against_linear_sidewall(right_shoulder, line_right_nm, line_top_y_nm, right_bottom_x_nm, bottom_width_eval_y_nm)
    bow_nm = float(max(left_bow_nm, right_bow_nm))

    process_time_s = float(process_cfg["duration_s"])
    oxide_etch_rate_nm_per_s = oxide_removed_avg_nm / process_time_s if process_time_s > 0.0 else 0.0
    oxide_etch_rate_A_per_s = oxide_etch_rate_nm_per_s * 10.0
    oxide_clear_threshold_nm = float(process_cfg.get("oxide_clear_threshold_nm", 2.0))
    oxide_clear_pct = 100.0 if field_oxide_remaining_nm <= oxide_clear_threshold_nm else 0.0

    metrics: dict[str, float | str | bool] = {
        "mode": str(provenance["mode"]),
        "process_model_name": str(provenance["process_model_name"]),
        "process_apply_called": bool(provenance["process_apply_called"]),
        "run_id": str(provenance["run_id"]),
        "source_profile_file": str(Path(output_profile_path)),
        "line_width_nominal_nm": line_width_nominal_nm,
        "line_width_mesh_top_nm": float(top_component_width_nm),
        "line_width_top_nm": float(line_width_nominal_nm),
        "line_width_bottom_nm": float(line_width_bottom_nm),
        "line_width_field_floor_nm": float(line_width_field_floor_nm),
        "line_top_y_nm": float(line_top_y_nm),
        "line_width_bottom_y_nm": float(bottom_width_eval_y_nm),
        "bottom_width_fraction_of_depth": float(bottom_width_fraction),
        "line_bottom_x_left_nm": float(left_bottom_x_nm),
        "line_bottom_x_right_nm": float(right_bottom_x_nm),
        "line_base_x_left_nm": float(left_base_x_nm),
        "line_base_x_right_nm": float(right_base_x_nm),
        "field_edge_y_left_nm": float(left_edge_y_nm),
        "field_edge_y_right_nm": float(right_edge_y_nm),
        "sidewall_angle_deg": float(sidewall_angle_deg),
        "bow_nm": float(bow_nm),
        "line_edge_undercut_nm": float(line_edge_undercut_nm),
        "field_surface_y_nm": float(field_surface_y_nm),
        "oxide_field_remaining_nm": float(field_oxide_remaining_nm),
        "oxide_removed_avg_nm": float(oxide_removed_avg_nm),
        "oxide_clear_pct": float(oxide_clear_pct),
        "silicon_field_recess_nm": float(silicon_field_recess_nm),
        "silicon_recess_max_nm": float(silicon_field_recess_nm),
        "mask_top_loss_nm": 0.0,
        "oxide_etch_rate_nm_per_s": float(oxide_etch_rate_nm_per_s),
        "oxide_etch_rate_A_per_s": float(oxide_etch_rate_A_per_s),
        "progress_fraction": float(max(0.0, min(1.0, oxide_removed_avg_nm / oxide_thickness_nm))),
        "process_time_s": process_time_s,
        "overetch_time_s": 0.0,
        "meanEnergy_eV": float(process_cfg["meanEnergy_eV"]),
        "sigmaEnergy_eV": float(process_cfg["sigmaEnergy_eV"]),
        "ionFlux": float(process_cfg["ionFlux"]),
        "etchantFlux": float(process_cfg["etchantFlux"]),
        "passivationFlux": float(process_cfg["passivationFlux"]),
        "energy_flux_proxy_eV_flux": float(process_cfg["ionFlux"]) * float(process_cfg["meanEnergy_eV"]),
        "etchant_to_ion_flux_ratio": float(process_cfg["etchantFlux"]) / max(float(process_cfg["ionFlux"]), 1.0e-9),
        "passivation_to_ion_flux_ratio": float(process_cfg["passivationFlux"]) / max(float(process_cfg["ionFlux"]), 1.0e-9),
        "directionality_proxy": float(process_cfg["meanEnergy_eV"]) / max(float(process_cfg["sigmaEnergy_eV"]), 1.0e-9),
    }
    return metrics


def write_metrics_yaml(metrics: dict[str, Any], output_path: Path | str) -> None:
    write_yaml(metrics, output_path)


def write_pvd_collection(output_path: Path | str, datasets: list[tuple[float, Path | str]]) -> Path:
    output = Path(output_path)
    output_parent = output.parent.resolve()
    rows = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for timestep, dataset_path in datasets:
        dataset = Path(dataset_path)
        resolved_dataset = dataset.resolve() if dataset.is_absolute() else (Path.cwd() / dataset).resolve()
        try:
            file_name = resolved_dataset.relative_to(output_parent).as_posix()
        except ValueError:
            file_name = resolved_dataset.as_posix()
        rows.append(
            f'    <DataSet timestep="{float(timestep):.9g}" group="" part="0" file="{escape(file_name)}"/>'
        )
    rows.extend(["  </Collection>", "</VTKFile>", ""])
    write_text("\n".join(rows), output)
    return output
