from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def ensure_directory(path: Path | str) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_yaml(path: Path | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in YAML file: {path}")
    return data


def write_yaml(data: Any, path: Path | str) -> None:
    output_path = Path(path)
    ensure_directory(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def write_text(text: str, path: Path | str) -> None:
    output_path = Path(path)
    ensure_directory(output_path.parent)
    output_path.write_text(text, encoding="utf-8")


def write_json(data: Any, path: Path | str) -> None:
    output_path = Path(path)
    ensure_directory(output_path.parent)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def deep_merge_dicts(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def save_dataframe(df: pd.DataFrame, path: Path | str) -> None:
    output_path = Path(path)
    ensure_directory(output_path.parent)
    df.to_csv(output_path, index=False)


def parse_bool_or_auto(value: str) -> str | bool:
    lowered = value.strip().lower()
    if lowered == "auto":
        return "auto"
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Unsupported boolean/auto value: {value}")


def clone_geometry(geometry: dict[str, Any]) -> dict[str, Any]:
    cloned = dict(geometry)
    cloned["x_coords_nm"] = np.array(geometry["x_coords_nm"], dtype=float, copy=True)
    cloned["z_coords_nm"] = np.array(geometry["z_coords_nm"], dtype=float, copy=True)
    cloned["material_map"] = np.array(geometry["material_map"], dtype=int, copy=True)
    cloned["meta"] = dict(geometry["meta"])
    if "profile_points_nm" in geometry:
        cloned["profile_points_nm"] = [tuple(point) for point in geometry["profile_points_nm"]]
    return cloned


def feature_connected_air_mask(geometry: dict[str, Any]) -> np.ndarray:
    material_map = np.asarray(geometry["material_map"])
    mask_total_nm = float(geometry["meta"]["mask_total_nm"])
    grid_delta_nm = float(geometry["meta"]["grid_delta_nm"])
    visited = np.zeros_like(material_map, dtype=bool)
    stack: list[tuple[int, int]] = []

    seed_row = int(round((mask_total_nm - grid_delta_nm / 2.0) / grid_delta_nm))
    seed_row = max(0, min(material_map.shape[0] - 1, seed_row))

    seeded = False
    for ix in range(material_map.shape[1]):
        if material_map[seed_row, ix] == 0:
            visited[seed_row, ix] = True
            stack.append((seed_row, ix))
            seeded = True

    if not seeded:
        for ix in range(material_map.shape[1]):
            if material_map[0, ix] == 0:
                visited[0, ix] = True
                stack.append((0, ix))

    while stack:
        iz, ix = stack.pop()
        for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nz = iz + dz
            nx_idx = ix + dx
            if nz < 0 or nz >= material_map.shape[0]:
                continue
            if nx_idx < 0 or nx_idx >= material_map.shape[1]:
                continue
            if visited[nz, nx_idx]:
                continue
            if material_map[nz, nx_idx] != 0:
                continue
            visited[nz, nx_idx] = True
            stack.append((nz, nx_idx))

    return visited


def row_open_span_nm(mask: np.ndarray, x_coords_nm: np.ndarray, row_index: int, dx_nm: float) -> tuple[float, float, float]:
    indices = np.where(mask[row_index])[0]
    if len(indices) == 0:
        return (0.0, 0.0, 0.0)
    left_idx = int(indices.min())
    right_idx = int(indices.max())
    left_x = float(x_coords_nm[left_idx] - dx_nm / 2.0)
    right_x = float(x_coords_nm[right_idx] + dx_nm / 2.0)
    return (left_x, right_x, right_x - left_x)


def geometry_profile_points(geometry: dict[str, Any], air_mask: np.ndarray | None = None) -> list[tuple[float, float]]:
    if "profile_points_nm" in geometry and geometry["profile_points_nm"]:
        return [tuple(point) for point in geometry["profile_points_nm"]]

    _ = air_mask
    material_map = np.asarray(geometry["material_map"])
    x_coords = np.asarray(geometry["x_coords_nm"], dtype=float)
    z_coords = np.asarray(geometry["z_coords_nm"], dtype=float)
    dx_nm = float(geometry["meta"]["grid_delta_nm"])
    dz_nm = dx_nm

    surface_z_nm: list[float] = []
    for ix in range(material_map.shape[1]):
        solid_rows = np.where(material_map[:, ix] != 0)[0]
        if len(solid_rows) == 0:
            surface_z_nm.append(float(geometry["meta"]["total_depth_nm"]))
        else:
            first_solid_row = int(solid_rows.min())
            surface_z_nm.append(float(z_coords[first_solid_row] - dz_nm / 2.0))

    if not surface_z_nm:
        return [(-geometry["meta"]["domain_width_nm"] / 2.0, 0.0), (geometry["meta"]["domain_width_nm"] / 2.0, 0.0)]

    left_edges = x_coords - dx_nm / 2.0
    right_edges = x_coords + dx_nm / 2.0

    points: list[tuple[float, float]] = [(float(left_edges[0]), float(surface_z_nm[0]))]
    for ix in range(len(x_coords)):
        current_z = float(surface_z_nm[ix])
        points.append((float(right_edges[ix]), current_z))
        if ix < len(x_coords) - 1:
            next_z = float(surface_z_nm[ix + 1])
            if abs(next_z - current_z) > 1e-9:
                points.append((float(right_edges[ix]), next_z))
    return points


def profile_points_dataframe(geometry: dict[str, Any], air_mask: np.ndarray | None = None) -> pd.DataFrame:
    points = geometry_profile_points(geometry, air_mask=air_mask)
    return pd.DataFrame(
        {
            "point_order": list(range(len(points))),
            "x_nm": [float(point[0]) for point in points],
            "z_nm": [float(point[1]) for point in points],
        }
    )


def write_profile_csv(geometry: dict[str, Any], output_path: Path | str, air_mask: np.ndarray | None = None) -> None:
    save_dataframe(profile_points_dataframe(geometry, air_mask=air_mask), output_path)


def write_profile_vtp(geometry: dict[str, Any], output_path: Path | str, air_mask: np.ndarray | None = None) -> None:
    points = geometry_profile_points(geometry, air_mask=air_mask)
    ensure_directory(Path(output_path).parent)

    vtk_points = "\n".join(f"{x:.6f} {-z:.6f} 0.000000" for x, z in points)
    connectivity = " ".join(str(i) for i in range(len(points)))
    offsets = str(len(points))
    xml = f"""<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">
  <PolyData>
    <Piece NumberOfPoints="{len(points)}" NumberOfLines="1">
      <Points>
        <DataArray type="Float32" NumberOfComponents="3" format="ascii">
          {vtk_points}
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
    Path(output_path).write_text(xml, encoding="utf-8")
