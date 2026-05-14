from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from io_utils import load_yaml, write_profile_vtp


def load_geometry_config(path: Path | str) -> dict[str, Any]:
    return load_yaml(path)


def build_initial_geometry(config: dict[str, Any], output_path: Path | str | None = None) -> dict[str, Any]:
    line_cfg = config["line"]
    layers_cfg = config["layers"]
    mesh_cfg = config["mesh"]

    dx_nm = float(mesh_cfg["grid_delta_nm"])
    pattern_style = str(line_cfg.get("pattern_style", "line_opening")).strip().lower()
    domain_width_nm = float(line_cfg["domain_width_nm"])
    open_cd_nm = float(line_cfg["open_cd_nm"])
    feature_width_nm = float(line_cfg.get("feature_width_nm", line_cfg.get("mask_line_width_nm", open_cd_nm)))
    half_width_nm = domain_width_nm / 2.0

    siarc_nm = float(layers_cfg["siarc_nm"])
    soc_nm = float(layers_cfg["soc_nm"])
    oxide_nm = float(layers_cfg["oxide_nm"])
    silicon_buffer_nm = float(layers_cfg["silicon_buffer_nm"])

    mask_total_nm = siarc_nm + soc_nm
    oxide_top_nm = mask_total_nm
    silicon_top_nm = oxide_top_nm + oxide_nm
    total_depth_nm = silicon_top_nm + silicon_buffer_nm

    x_coords_nm = np.arange(-half_width_nm + dx_nm / 2.0, half_width_nm, dx_nm, dtype=float)
    z_coords_nm = np.arange(dx_nm / 2.0, total_depth_nm, dx_nm, dtype=float)

    material_map = np.zeros((len(z_coords_nm), len(x_coords_nm)), dtype=int)
    open_region = np.abs(x_coords_nm) <= open_cd_nm / 2.0
    protected_line_region = np.abs(x_coords_nm) <= feature_width_nm / 2.0

    for iz, z_nm in enumerate(z_coords_nm):
        if z_nm <= siarc_nm:
            if pattern_style == "isolated_line":
                row = np.where(protected_line_region, 1, 0)
            else:
                row = np.where(open_region, 0, 1)
        elif z_nm <= mask_total_nm:
            if pattern_style == "isolated_line":
                row = np.where(protected_line_region, 2, 0)
            else:
                row = np.where(open_region, 0, 2)
        elif z_nm <= silicon_top_nm:
            row = np.full_like(x_coords_nm, 3, dtype=int)
        else:
            row = np.full_like(x_coords_nm, 4, dtype=int)
        material_map[iz, :] = row

    geometry = {
        "units": config.get("units", "nm"),
        "x_coords_nm": x_coords_nm,
        "z_coords_nm": z_coords_nm,
        "material_map": material_map,
        "meta": {
            "grid_delta_nm": dx_nm,
            "domain_width_nm": domain_width_nm,
            "pitch_nm": float(line_cfg["pitch_nm"]),
            "open_cd_nm": open_cd_nm,
            "target_open_cd_nm": open_cd_nm,
            "feature_width_nm": feature_width_nm,
            "pattern_style": pattern_style,
            "feature_type": "isolated_line_2d_cross_section" if pattern_style == "isolated_line" else "line_opening_2d_cross_section",
            "invariant_axis": "y",
            "representation_note": "2D cross-section normal to the long line direction.",
            "mask_total_nm": mask_total_nm,
            "siarc_nm": siarc_nm,
            "soc_nm": soc_nm,
            "oxide_nm": oxide_nm,
            "oxide_top_nm": oxide_top_nm,
            "silicon_top_nm": silicon_top_nm,
            "silicon_buffer_nm": silicon_buffer_nm,
            "total_depth_nm": total_depth_nm,
            "z_positive_direction": "downward",
        },
    }

    if output_path is not None:
        save_initial_geometry(geometry, output_path)

    return geometry


def save_initial_geometry(geometry: dict[str, Any], output_path: Path | str) -> None:
    write_profile_vtp(geometry, output_path)
