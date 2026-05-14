from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from io_utils import ensure_directory, save_dataframe, write_yaml


COORD_COLUMNS = {"sample_id", "x_nm", "y_nm", "z_nm", "region", "normal_x", "normal_y", "normal_z"}


def _as_list(values: Any) -> list[Any]:
    if values is None:
        return []
    return list(values)


def _safe_len(values: Any) -> int:
    try:
        return len(values)
    except Exception:
        return 0


def mesh_element_counts(mesh: Any) -> dict[str, int]:
    counts: dict[str, int] = {"nodes": _safe_len(mesh.getNodes())}
    for label, method_name in [
        ("vertices", "getVertices"),
        ("lines", "getLines"),
        ("triangles", "getTriangles"),
        ("tetras", "getTetras"),
    ]:
        try:
            counts[label] = _safe_len(getattr(mesh, method_name)())
        except Exception:
            counts[label] = 0
    return counts


def mesh_data_inventory(mesh: Any) -> dict[str, Any]:
    cell_data = mesh.getCellData()
    scalar_labels: list[str] = []
    vector_labels: list[str] = []
    for index in range(int(cell_data.getScalarDataSize())):
        scalar_labels.append(str(cell_data.getScalarDataLabel(index)))
    for index in range(int(cell_data.getVectorDataSize())):
        vector_labels.append(str(cell_data.getVectorDataLabel(index)))
    return {
        "element_counts": mesh_element_counts(mesh),
        "scalar_labels": scalar_labels,
        "vector_labels": vector_labels,
    }


def _line_centers_nm(geometry_cfg: dict[str, Any]) -> list[float]:
    if "line_centers_nm" in geometry_cfg:
        return [float(center_nm) for center_nm in geometry_cfg["line_centers_nm"]]
    line_count = int(geometry_cfg.get("line_count", 1))
    line_pitch_nm = float(geometry_cfg.get("line_pitch_nm", geometry_cfg["domain_width_nm"]))
    line_center_nm = float(geometry_cfg.get("line_center_nm", 0.0))
    start_center_nm = line_center_nm - 0.5 * line_pitch_nm * float(line_count - 1)
    return [start_center_nm + float(index) * line_pitch_nm for index in range(line_count)]


def classify_flux_region(
    x_nm: float,
    y_nm: float,
    normal: tuple[float, float, float],
    geometry_cfg: dict[str, Any],
    stack_summary: dict[str, Any],
) -> str:
    focus_center_nm = _line_centers_nm(geometry_cfg)[len(_line_centers_nm(geometry_cfg)) // 2]
    half_width_nm = 0.5 * float(geometry_cfg["line_width_nm"])
    line_left_nm = focus_center_nm - half_width_nm
    line_right_nm = focus_center_nm + half_width_nm
    oxide_top_nm = float(stack_summary.get("oxide_top_nm", 0.0))
    substrate_top_nm = float(stack_summary.get("substrate_top_nm", 0.0))
    nx, ny, _ = normal

    if line_left_nm <= x_nm <= line_right_nm:
        if y_nm >= oxide_top_nm - 2.0 * float(geometry_cfg.get("grid_delta_nm", 1.0)):
            return "protected_line_top"
        return "protected_line_side_or_under"
    if abs(nx) > max(abs(ny), 0.35):
        return "sidewall_or_edge"
    if y_nm <= substrate_top_nm + 0.15 * max(1.0, oxide_top_nm - substrate_top_nm):
        return "near_bottom_field"
    if y_nm < oxide_top_nm - 0.25 * max(1.0, oxide_top_nm - substrate_top_nm):
        return "etched_field_wall"
    return "open_field_top"


def flux_mesh_dataframe(mesh: Any, geometry_cfg: dict[str, Any], stack_summary: dict[str, Any]) -> pd.DataFrame:
    nodes = mesh.getNodes()
    rows: list[dict[str, Any]] = []
    for sample_id, node in enumerate(nodes):
        rows.append(
            {
                "sample_id": int(sample_id),
                "x_nm": float(node[0]),
                "y_nm": float(node[1]),
                "z_nm": float(node[2]),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    cell_data = mesh.getCellData()
    for index in range(int(cell_data.getScalarDataSize())):
        label = str(cell_data.getScalarDataLabel(index))
        values = _as_list(cell_data.getScalarData(index))
        if len(values) == len(df):
            df[label] = [float(value) for value in values]

    normals: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(df)
    for index in range(int(cell_data.getVectorDataSize())):
        label = str(cell_data.getVectorDataLabel(index))
        values = _as_list(cell_data.getVectorData(index))
        if len(values) != len(df):
            continue
        if label == "Normals":
            normals = [(float(value[0]), float(value[1]), float(value[2])) for value in values]
        for component_id, suffix in enumerate(["x", "y", "z"]):
            df[f"{label}_{suffix}"] = [float(value[component_id]) for value in values]

    if "Normals_x" in df.columns:
        df["normal_x"] = df["Normals_x"]
        df["normal_y"] = df["Normals_y"]
        df["normal_z"] = df["Normals_z"]
    else:
        df["normal_x"] = 0.0
        df["normal_y"] = 0.0
        df["normal_z"] = 0.0

    df["region"] = [
        classify_flux_region(
            x_nm=float(row.x_nm),
            y_nm=float(row.y_nm),
            normal=normals[int(row.sample_id)],
            geometry_cfg=geometry_cfg,
            stack_summary=stack_summary,
        )
        for row in df.itertuples(index=False)
    ]
    return df


def summarize_flux_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    excluded_prefixes = ("Normals_",)
    fields = [
        column
        for column in df.columns
        if column not in COORD_COLUMNS
        and not any(column.startswith(prefix) for prefix in excluded_prefixes)
        and pd.api.types.is_numeric_dtype(df[column])
    ]
    rows: list[dict[str, Any]] = []
    for region, region_df in [("ALL", df), *[(name, group) for name, group in df.groupby("region")]]:
        for field in fields:
            values = region_df[field].dropna().astype(float)
            if values.empty:
                continue
            rows.append(
                {
                    "region": str(region),
                    "field": str(field),
                    "count": int(values.size),
                    "min": float(values.min()),
                    "p05": float(values.quantile(0.05)),
                    "mean": float(values.mean()),
                    "median": float(values.median()),
                    "p95": float(values.quantile(0.95)),
                    "max": float(values.max()),
                    "std": float(values.std(ddof=0)),
                }
            )
    return pd.DataFrame(rows)


def flux_histogram_dataframe(df: pd.DataFrame, bins: int = 32) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    fields = [
        column
        for column in df.columns
        if column not in COORD_COLUMNS
        and not column.startswith("Normals_")
        and pd.api.types.is_numeric_dtype(df[column])
    ]
    rows: list[dict[str, Any]] = []
    for field in fields:
        values = df[field].dropna().astype(float).to_numpy()
        if values.size == 0:
            continue
        counts, edges = np.histogram(values, bins=int(bins))
        for bin_id, count in enumerate(counts):
            rows.append(
                {
                    "field": str(field),
                    "bin_id": int(bin_id),
                    "bin_left": float(edges[bin_id]),
                    "bin_right": float(edges[bin_id + 1]),
                    "count": int(count),
                }
            )
    return pd.DataFrame(rows)


def write_flux_mesh_outputs(
    module: Any,
    mesh: Any,
    output_dir: Path | str,
    prefix: str,
    geometry_cfg: dict[str, Any],
    stack_summary: dict[str, Any],
) -> dict[str, str]:
    output = ensure_directory(output_dir)
    vtp_path = output / f"{prefix}_flux_mesh.vtp"
    samples_path = output / f"{prefix}_flux_samples.csv"
    summary_path = output / f"{prefix}_flux_summary.csv"
    histograms_path = output / f"{prefix}_flux_histograms.csv"
    inventory_path = output / f"{prefix}_flux_inventory.yaml"

    module.ls.VTKWriter(mesh, str(vtp_path)).apply()
    samples_df = flux_mesh_dataframe(mesh, geometry_cfg=geometry_cfg, stack_summary=stack_summary)
    save_dataframe(samples_df, samples_path)
    summary_df = summarize_flux_dataframe(samples_df)
    save_dataframe(summary_df, summary_path)
    histogram_df = flux_histogram_dataframe(samples_df)
    save_dataframe(histogram_df, histograms_path)
    inventory = mesh_data_inventory(mesh)
    inventory["outputs"] = {
        "flux_mesh_vtp": str(vtp_path.resolve()),
        "flux_samples_csv": str(samples_path.resolve()),
        "flux_summary_csv": str(summary_path.resolve()),
        "flux_histograms_csv": str(histograms_path.resolve()),
    }
    write_yaml(inventory, inventory_path)
    return {
        "flux_mesh_vtp": str(vtp_path.resolve()),
        "flux_samples_csv": str(samples_path.resolve()),
        "flux_summary_csv": str(summary_path.resolve()),
        "flux_histograms_csv": str(histograms_path.resolve()),
        "flux_inventory_yaml": str(inventory_path.resolve()),
    }
