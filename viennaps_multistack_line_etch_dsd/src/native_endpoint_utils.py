from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from io_utils import save_dataframe


def material_id_by_label(material_legend: list[dict[str, Any]]) -> dict[str, int]:
    return {str(entry["label"]): int(entry["material_id"]) for entry in material_legend}


def _line_centers_nm(geometry_cfg: dict[str, Any]) -> list[float]:
    if "line_centers_nm" in geometry_cfg:
        return [float(center_nm) for center_nm in geometry_cfg["line_centers_nm"]]
    line_count = int(geometry_cfg.get("line_count", 1))
    line_pitch_nm = float(geometry_cfg.get("line_pitch_nm", geometry_cfg["domain_width_nm"]))
    line_center_nm = float(geometry_cfg.get("line_center_nm", 0.0))
    start_center_nm = line_center_nm - 0.5 * line_pitch_nm * float(line_count - 1)
    return [start_center_nm + float(index) * line_pitch_nm for index in range(line_count)]


def field_sample_windows(geometry_cfg: dict[str, Any], margin_nm: float | None = None) -> list[tuple[float, float]]:
    line_centers = _line_centers_nm(geometry_cfg)
    focus_index = len(line_centers) // 2
    focus_center = line_centers[focus_index]
    half_width = 0.5 * float(geometry_cfg["line_width_nm"])
    margin = float(margin_nm if margin_nm is not None else geometry_cfg.get("field_sampling_margin_nm", 12.0))

    windows: list[tuple[float, float]] = []
    if focus_index > 0:
        left_neighbor = line_centers[focus_index - 1]
        windows.append((left_neighbor + half_width + margin, focus_center - half_width - margin))
    if focus_index < len(line_centers) - 1:
        right_neighbor = line_centers[focus_index + 1]
        windows.append((focus_center + half_width + margin, line_centers[focus_index + 1] - half_width - margin))
    return [(float(left), float(right)) for left, right in windows if right > left]


def _surface_material_ids(mesh: Any) -> list[int]:
    cell_data = mesh.getCellData()
    for index in range(int(cell_data.getScalarDataSize())):
        if str(cell_data.getScalarDataLabel(index)) == "MaterialIds":
            return [int(round(value)) for value in cell_data.getScalarData(index)]
    return []


def _segment_crossing_y(x_nm: float, x0: float, y0: float, x1: float, y1: float) -> float | None:
    x_min = min(x0, x1)
    x_max = max(x0, x1)
    if x_nm < x_min - 1.0e-9 or x_nm > x_max + 1.0e-9:
        return None
    if abs(x1 - x0) < 1.0e-9:
        return max(y0, y1)
    fraction = (x_nm - x0) / (x1 - x0)
    if fraction < -1.0e-9 or fraction > 1.0 + 1.0e-9:
        return None
    return float(y0 + fraction * (y1 - y0))


def material_top_y_samples(
    surface_mesh: Any,
    material_id: int,
    x_samples_nm: list[float],
) -> list[float]:
    nodes = surface_mesh.getNodes()
    lines = surface_mesh.getLines()
    material_ids = _surface_material_ids(surface_mesh)
    if not nodes or not lines or not material_ids:
        return [float("nan")] * len(x_samples_nm)

    material_segments: list[tuple[float, float, float, float]] = []
    for line_id, material in enumerate(material_ids):
        if int(material) != int(material_id) or line_id >= len(lines):
            continue
        start_node, end_node = lines[line_id]
        n0 = nodes[int(start_node)]
        n1 = nodes[int(end_node)]
        material_segments.append((float(n0[0]), float(n0[1]), float(n1[0]), float(n1[1])))

    y_samples: list[float] = []
    for x_nm in x_samples_nm:
        candidates = [
            y_nm
            for x0, y0, x1, y1 in material_segments
            for y_nm in [_segment_crossing_y(float(x_nm), x0, y0, x1, y1)]
            if y_nm is not None
        ]
        y_samples.append(float(max(candidates)) if candidates else float("nan"))
    return y_samples


def mesh_material_line_lengths(surface_mesh: Any, material_legend: list[dict[str, Any]]) -> dict[str, float]:
    nodes = surface_mesh.getNodes()
    lines = surface_mesh.getLines()
    material_ids = _surface_material_ids(surface_mesh)
    label_by_id = {int(entry["material_id"]): str(entry["label"]) for entry in material_legend}
    lengths = {str(entry["label"]): 0.0 for entry in material_legend}
    for line_id, material_id in enumerate(material_ids):
        if line_id >= len(lines):
            continue
        start_node, end_node = lines[line_id]
        n0 = nodes[int(start_node)]
        n1 = nodes[int(end_node)]
        length = math.dist((float(n0[0]), float(n0[1]), float(n0[2])), (float(n1[0]), float(n1[1]), float(n1[2])))
        label = label_by_id.get(int(material_id), f"material_{int(material_id)}")
        lengths[label] = lengths.get(label, 0.0) + float(length)
    return lengths


def endpoint_observables(
    surface_mesh: Any,
    geometry_cfg: dict[str, Any],
    stack_summary: dict[str, Any],
    material_legend: list[dict[str, Any]],
    process_time_s: float,
    x_samples_per_window: int = 81,
    oxide_clear_threshold_nm: float = 2.0,
) -> dict[str, Any]:
    ids = material_id_by_label(material_legend)
    if "OXIDE" not in ids or "SILICON" not in ids:
        raise ValueError("Endpoint observables require OXIDE and SILICON material IDs.")

    windows = field_sample_windows(geometry_cfg)
    x_samples: list[float] = []
    for left_nm, right_nm in windows:
        x_samples.extend([float(value) for value in np.linspace(left_nm, right_nm, int(x_samples_per_window))])
    if not x_samples:
        raise ValueError("No exposed field sampling windows were found for endpoint detection.")

    substrate_top_nm = float(stack_summary["substrate_top_nm"])
    oxide_top_nm = float(stack_summary["oxide_top_nm"])
    oxide_thickness_nm = oxide_top_nm - substrate_top_nm
    oxide_y = material_top_y_samples(surface_mesh, ids["OXIDE"], x_samples)
    silicon_y = material_top_y_samples(surface_mesh, ids["SILICON"], x_samples)

    rows: list[dict[str, Any]] = []
    oxide_remaining_values: list[float] = []
    silicon_recess_values: list[float] = []
    clear_count = 0
    for x_nm, oxide_top_y, silicon_top_y in zip(x_samples, oxide_y, silicon_y):
        oxide_remaining_nm = max(0.0, float(oxide_top_y) - substrate_top_nm) if not math.isnan(oxide_top_y) else 0.0
        silicon_recess_nm = max(0.0, substrate_top_nm - float(silicon_top_y)) if not math.isnan(silicon_top_y) else 0.0
        is_clear = oxide_remaining_nm <= oxide_clear_threshold_nm
        clear_count += int(is_clear)
        oxide_remaining_values.append(float(oxide_remaining_nm))
        silicon_recess_values.append(float(silicon_recess_nm))
        rows.append(
            {
                "process_time_s": float(process_time_s),
                "x_nm": float(x_nm),
                "oxide_top_y_nm": float(oxide_top_y) if not math.isnan(oxide_top_y) else float("nan"),
                "silicon_top_y_nm": float(silicon_top_y) if not math.isnan(silicon_top_y) else float("nan"),
                "oxide_remaining_nm": float(oxide_remaining_nm),
                "silicon_recess_nm": float(silicon_recess_nm),
                "oxide_clear": bool(is_clear),
            }
        )

    oxide_remaining = np.array(oxide_remaining_values, dtype=float)
    silicon_recess = np.array(silicon_recess_values, dtype=float)
    clear_fraction = float(clear_count / max(1, len(x_samples)))
    material_lengths = mesh_material_line_lengths(surface_mesh, material_legend)
    observables: dict[str, Any] = {
        "process_time_s": float(process_time_s),
        "field_sample_count": int(len(x_samples)),
        "oxide_remaining_mean_nm": float(np.mean(oxide_remaining)),
        "oxide_remaining_min_nm": float(np.min(oxide_remaining)),
        "oxide_remaining_p05_nm": float(np.quantile(oxide_remaining, 0.05)),
        "oxide_remaining_median_nm": float(np.median(oxide_remaining)),
        "oxide_remaining_max_nm": float(np.max(oxide_remaining)),
        "oxide_removed_mean_nm": float(max(0.0, oxide_thickness_nm - np.mean(oxide_remaining))),
        "oxide_clear_fraction": clear_fraction,
        "oxide_clear_pct": float(100.0 * clear_fraction),
        "first_si_exposure_detected": bool(clear_fraction > 0.0),
        "silicon_recess_mean_nm": float(np.mean(silicon_recess)),
        "silicon_recess_max_nm": float(np.max(silicon_recess)),
        "oxide_clear_threshold_nm": float(oxide_clear_threshold_nm),
    }
    for label, length in material_lengths.items():
        observables[f"surface_length_{label}_nm"] = float(length)
    return {"summary": observables, "samples": pd.DataFrame(rows)}


def write_endpoint_observables(
    surface_mesh: Any,
    geometry_cfg: dict[str, Any],
    stack_summary: dict[str, Any],
    material_legend: list[dict[str, Any]],
    process_time_s: float,
    output_samples_path: Path | str,
    x_samples_per_window: int,
    oxide_clear_threshold_nm: float,
) -> dict[str, Any]:
    result = endpoint_observables(
        surface_mesh=surface_mesh,
        geometry_cfg=geometry_cfg,
        stack_summary=stack_summary,
        material_legend=material_legend,
        process_time_s=process_time_s,
        x_samples_per_window=x_samples_per_window,
        oxide_clear_threshold_nm=oxide_clear_threshold_nm,
    )
    save_dataframe(result["samples"], output_samples_path)
    return result["summary"]
