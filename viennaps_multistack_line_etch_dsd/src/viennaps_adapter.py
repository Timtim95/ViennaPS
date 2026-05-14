from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from io_utils import clone_geometry, feature_connected_air_mask, write_profile_vtp


_VIENNAPS_IMPORT_ERROR: str | None = None
_VIENNAPS_MODULE: Any | None = None

MATERIAL_ID_TO_NAME = {
    0: "AIR",
    1: "SIARC",
    2: "SOC",
    3: "OXIDE",
    4: "SILICON",
}


def _load_viennaps() -> Any | None:
    global _VIENNAPS_IMPORT_ERROR
    global _VIENNAPS_MODULE

    if _VIENNAPS_MODULE is not None:
        return _VIENNAPS_MODULE
    if _VIENNAPS_IMPORT_ERROR is not None:
        return None

    try:
        import viennaps as vps  # type: ignore

        _VIENNAPS_MODULE = vps
        return vps
    except Exception as exc:  # pragma: no cover - depends on local install
        _VIENNAPS_IMPORT_ERROR = str(exc)
        return None


def viennaps_status_message() -> str:
    module = _load_viennaps()
    if module is not None:
        return f"ViennaPS available: {getattr(module, '__file__', 'module path unknown')}"
    return (
        "ViennaPS unavailable. Install the matching Python bindings with "
        "`pip install ViennaPS` or make sure the compiled ViennaPS package is on PYTHONPATH. "
        f"Import error: {_VIENNAPS_IMPORT_ERROR}"
    )


def is_viennaps_available() -> bool:
    return _load_viennaps() is not None


def setup_dimension(dim: int) -> bool:
    vps = _load_viennaps()
    if vps is None:
        return False
    try:
        vps.setDimension(dim)
        return True
    except Exception:
        return False


def create_domain_from_geometry(geometry: dict[str, Any]) -> Any | None:
    _ = geometry
    vps = _load_viennaps()
    if vps is None:
        return None
    if not all(hasattr(vps, attr) for attr in ("Domain", "Process", "Writer")):
        raise NotImplementedError("Installed ViennaPS bindings do not expose the expected Domain/Process/Writer API.")
    raise NotImplementedError(
        "Direct ViennaPS geometry construction for this multistack line framework is not implemented yet. "
        "The fallback topography emulator will be used instead."
    )


def write_vtp(profile: dict[str, Any], output_path: Path | str) -> None:
    write_profile_vtp(profile, output_path)


def read_vtp_or_profile(path: Path | str) -> dict[str, Any]:
    return {"path": str(path), "exists": Path(path).exists()}


def _material_name(material_id: int) -> str:
    return MATERIAL_ID_TO_NAME.get(int(material_id), "AIR")


def _first_solid_row_from_top(air_mask: np.ndarray, column_index: int) -> int | None:
    air_rows = np.where(air_mask[:, column_index])[0]
    if len(air_rows) == 0:
        return None
    start_row = int(air_rows.max()) + 1
    if start_row >= air_mask.shape[0]:
        return None
    return start_row


def _top_solid_row(material_map: np.ndarray, column_index: int) -> int | None:
    solid_rows = np.where(material_map[:, column_index] != 0)[0]
    if len(solid_rows) == 0:
        return None
    return int(solid_rows.min())


def _feature_depths_nm(geometry: dict[str, Any], air_mask: np.ndarray | None = None) -> np.ndarray:
    air_mask = feature_connected_air_mask(geometry) if air_mask is None else air_mask
    z_coords = np.asarray(geometry["z_coords_nm"], dtype=float)
    dz_nm = float(geometry["meta"]["grid_delta_nm"])
    depths = np.zeros(air_mask.shape[1], dtype=float)

    for ix in range(air_mask.shape[1]):
        rows = np.where(air_mask[:, ix])[0]
        if len(rows) == 0:
            continue
        deepest_row = int(rows.max())
        depths[ix] = float(z_coords[deepest_row] + dz_nm / 2.0)

    return depths


def _oxide_clear_summary(geometry: dict[str, Any]) -> tuple[np.ndarray, float]:
    meta = geometry["meta"]
    x_coords = np.asarray(geometry["x_coords_nm"], dtype=float)
    air_mask = feature_connected_air_mask(geometry)
    depths = _feature_depths_nm(geometry, air_mask=air_mask)
    pattern_style = str(meta.get("pattern_style", "line_opening")).strip().lower()
    if pattern_style == "isolated_line":
        pitch_half_width = float(meta.get("pitch_nm", meta["domain_width_nm"])) / 2.0
        feature_half_width = float(meta["feature_width_nm"]) / 2.0
        open_cols = np.where(
            (np.abs(x_coords) > feature_half_width + meta["grid_delta_nm"] / 2.0)
            & (np.abs(x_coords) <= pitch_half_width + meta["grid_delta_nm"] / 2.0)
        )[0]
    else:
        open_cols = np.where(np.abs(x_coords) <= meta["open_cd_nm"] / 2.0 + meta["grid_delta_nm"] / 2.0)[0]

    oxide_top_nm = float(meta["oxide_top_nm"])
    silicon_top_nm = float(meta["silicon_top_nm"])
    oxide_thickness_nm = silicon_top_nm - oxide_top_nm
    remaining = np.zeros(len(open_cols), dtype=float)
    for idx, ix in enumerate(open_cols):
        removed = max(0.0, depths[ix] - oxide_top_nm)
        remaining[idx] = min(oxide_thickness_nm, max(0.0, oxide_thickness_nm - removed))

    clear_threshold_nm = 2.0
    clear_pct = 100.0 * float(np.mean(remaining <= clear_threshold_nm)) if len(remaining) else 0.0
    return remaining, clear_pct


def _initialize_fallback_state(initial_geometry: dict[str, Any]) -> dict[str, Any]:
    geometry = clone_geometry(initial_geometry)
    nz, nx = geometry["material_map"].shape
    return {
        "geometry": geometry,
        "mode": "fallback_emulator",
        "time_min": 0.0,
        "bottom_budget_nm": np.zeros(nx, dtype=float),
        "top_budget_nm": np.zeros(nx, dtype=float),
        "left_budget_nm": np.zeros(nz, dtype=float),
        "right_budget_nm": np.zeros(nz, dtype=float),
        "oxide_clear_time_min": None,
        "oxide_clear_pct": 0.0,
        "warnings": [],
    }


def _run_isolated_line_etch_step(
    state: dict[str, Any],
    rate_table: dict[str, dict[str, float]],
    plasma: dict[str, float],
    time_step_min: float,
) -> dict[str, Any]:
    _ = plasma
    geometry = state["geometry"]
    material_map = geometry["material_map"]
    meta = geometry["meta"]
    x_coords = np.asarray(geometry["x_coords_nm"], dtype=float)
    dx_nm = float(meta["grid_delta_nm"])
    dz_nm = dx_nm
    feature_half_width = float(meta["feature_width_nm"]) / 2.0
    pitch_half_width = float(meta.get("pitch_nm", meta["domain_width_nm"])) / 2.0

    feature_cols = np.where(np.abs(x_coords) <= feature_half_width + dx_nm / 2.0)[0]
    field_cols = np.where(
        (np.abs(x_coords) > feature_half_width + dx_nm / 2.0)
        & (np.abs(x_coords) <= pitch_half_width + dx_nm / 2.0)
    )[0]

    for ix in field_cols:
        top_row = _top_solid_row(material_map, int(ix))
        if top_row is None:
            continue
        material_name = _material_name(int(material_map[top_row, ix]))
        rate_nm_per_min = rate_table[material_name]["total_bottom_rate_nm_per_min"]
        state["top_budget_nm"][ix] += rate_nm_per_min * time_step_min
        while state["top_budget_nm"][ix] >= dz_nm:
            top_row = _top_solid_row(material_map, int(ix))
            if top_row is None:
                break
            material_map[top_row, ix] = 0
            state["top_budget_nm"][ix] -= dz_nm

    for ix in feature_cols:
        top_row = _top_solid_row(material_map, int(ix))
        if top_row is None:
            continue
        material_name = _material_name(int(material_map[top_row, ix]))
        if material_name not in {"SIARC", "SOC"}:
            continue
        top_rate = 0.03 * rate_table[material_name]["total_bottom_rate_nm_per_min"]
        state["top_budget_nm"][ix] += top_rate * time_step_min
        while state["top_budget_nm"][ix] >= dz_nm:
            top_row = _top_solid_row(material_map, int(ix))
            if top_row is None or _material_name(int(material_map[top_row, ix])) not in {"SIARC", "SOC"}:
                break
            material_map[top_row, ix] = 0
            state["top_budget_nm"][ix] -= dz_nm

    state["time_min"] += time_step_min
    _, state["oxide_clear_pct"] = _oxide_clear_summary(geometry)
    if state["oxide_clear_pct"] >= 99.0 and state["oxide_clear_time_min"] is None:
        state["oxide_clear_time_min"] = float(state["time_min"])
    return state


def run_etch_step(
    state: dict[str, Any],
    rate_table: dict[str, dict[str, float]],
    plasma: dict[str, float],
    time_step_min: float,
) -> dict[str, Any]:
    if state.get("mode") != "fallback_emulator":
        raise NotImplementedError("Only the fallback emulator run_etch_step is implemented in this framework version.")

    geometry = state["geometry"]
    if str(geometry["meta"].get("pattern_style", "line_opening")).strip().lower() == "isolated_line":
        return _run_isolated_line_etch_step(state, rate_table, plasma, time_step_min)

    material_map = geometry["material_map"]
    meta = geometry["meta"]
    x_coords = np.asarray(geometry["x_coords_nm"], dtype=float)
    z_coords = np.asarray(geometry["z_coords_nm"], dtype=float)
    dx_nm = float(meta["grid_delta_nm"])
    dz_nm = dx_nm

    # Modest top-surface erosion on any exposed top mask surface.
    for ix in range(material_map.shape[1]):
        top_material = int(material_map[0, ix])
        if top_material == 0:
            continue
        material_name = _material_name(top_material)
        top_rate = 0.15 * rate_table[material_name]["total_bottom_rate_nm_per_min"]
        state["top_budget_nm"][ix] += top_rate * time_step_min
        while state["top_budget_nm"][ix] >= dz_nm and material_map[0, ix] != 0:
            material_map[0, ix] = 0
            state["top_budget_nm"][ix] -= dz_nm
            break

    air_mask = feature_connected_air_mask(geometry)
    current_width_nm = max(meta["open_cd_nm"], 1.0)
    center_row_candidates = np.where(air_mask[:, np.argmin(np.abs(x_coords))])[0]
    if len(center_row_candidates):
        center_row = int(center_row_candidates.max())
        row_indices = np.where(air_mask[center_row])[0]
        if len(row_indices):
            current_width_nm = float((row_indices.max() - row_indices.min() + 1) * dx_nm)

    for ix in range(material_map.shape[1]):
        first_solid = _first_solid_row_from_top(air_mask, ix)
        if first_solid is None or first_solid >= material_map.shape[0]:
            continue
        material_id = int(material_map[first_solid, ix])
        if material_id == 0:
            continue
        material_name = _material_name(material_id)
        depth_nm = float(z_coords[first_solid])
        aspect_ratio = max(0.0, (depth_nm - meta["oxide_top_nm"]) / max(current_width_nm, dx_nm))
        arde_factor = 1.0 / (1.0 + 0.18 * aspect_ratio)
        lateral_overhang_nm = max(0.0, abs(float(x_coords[ix])) - meta["open_cd_nm"] / 2.0)
        edge_shadow_factor = 1.0 if lateral_overhang_nm <= 0.0 else max(0.15, math.exp(-lateral_overhang_nm / 20.0))
        rate_nm_per_min = rate_table[material_name]["total_bottom_rate_nm_per_min"] * arde_factor * edge_shadow_factor
        state["bottom_budget_nm"][ix] += rate_nm_per_min * time_step_min

        while state["bottom_budget_nm"][ix] >= dz_nm and first_solid < material_map.shape[0]:
            if material_map[first_solid, ix] == 0:
                first_solid += 1
                continue
            material_map[first_solid, ix] = 0
            state["bottom_budget_nm"][ix] -= dz_nm
            first_solid += 1

    air_mask = feature_connected_air_mask(geometry)
    silicon_top_nm = float(meta["silicon_top_nm"])
    profile_strength = 1.0 + 0.12 * max(0.0, plasma["pressure_norm"])

    for iz in range(material_map.shape[0]):
        row = air_mask[iz]
        indices = np.where(row)[0]
        if len(indices) == 0:
            continue
        left_air = int(indices.min())
        right_air = int(indices.max())
        depth_nm = float(z_coords[iz])
        depth_fraction = min(1.0, depth_nm / max(silicon_top_nm, dx_nm))
        bow_multiplier = 1.0 + 0.05 * math.sin(math.pi * depth_fraction)
        microtrench_multiplier = 1.0 + 0.35 * plasma["microtrench_risk_base"] * math.exp(
            -((depth_nm - silicon_top_nm) / max(20.0, 4.0 * dx_nm)) ** 2
        )
        row_multiplier = profile_strength * bow_multiplier * microtrench_multiplier

        if left_air - 1 >= 0:
            left_idx = left_air - 1
            material_name = _material_name(int(material_map[iz, left_idx]))
            if material_name != "AIR":
                state["left_budget_nm"][iz] += rate_table[material_name]["total_sidewall_rate_nm_per_min"] * row_multiplier * time_step_min
                while state["left_budget_nm"][iz] >= dx_nm and left_idx >= 0 and material_map[iz, left_idx] != 0:
                    material_map[iz, left_idx] = 0
                    state["left_budget_nm"][iz] -= dx_nm
                    left_idx -= 1

        if right_air + 1 < material_map.shape[1]:
            right_idx = right_air + 1
            material_name = _material_name(int(material_map[iz, right_idx]))
            if material_name != "AIR":
                state["right_budget_nm"][iz] += rate_table[material_name]["total_sidewall_rate_nm_per_min"] * row_multiplier * time_step_min
                while (
                    state["right_budget_nm"][iz] >= dx_nm
                    and right_idx < material_map.shape[1]
                    and material_map[iz, right_idx] != 0
                ):
                    material_map[iz, right_idx] = 0
                    state["right_budget_nm"][iz] -= dx_nm
                    right_idx += 1

    state["time_min"] += time_step_min
    _, state["oxide_clear_pct"] = _oxide_clear_summary(geometry)
    if state["oxide_clear_pct"] >= 99.0 and state["oxide_clear_time_min"] is None:
        state["oxide_clear_time_min"] = float(state["time_min"])

    return state


def simulate_profile_evolution(
    initial_geometry: dict[str, Any],
    simulation_cfg: dict[str, Any],
    rate_table: dict[str, dict[str, float]],
    plasma: dict[str, float],
    use_viennaps: str | bool = "auto",
) -> dict[str, Any]:
    warnings: list[str] = []
    requested_viennaps = use_viennaps is True or use_viennaps == "auto"

    if requested_viennaps and is_viennaps_available():
        try:
            setup_dimension(int(simulation_cfg.get("dimension", 2)))
            create_domain_from_geometry(initial_geometry)
        except NotImplementedError as exc:
            warnings.append(str(exc))
        except Exception as exc:
            warnings.append(f"ViennaPS setup failed, falling back to emulator: {exc}")
    elif requested_viennaps:
        warnings.append(viennaps_status_message())

    state = _initialize_fallback_state(initial_geometry)
    state["warnings"].extend(warnings)

    max_time_min = float(simulation_cfg["max_time_min"])
    time_step_min = float(simulation_cfg["time_step_min"])
    overetch_fraction = float(simulation_cfg["overetch_fraction"])
    stop_on_oxide_clear = bool(simulation_cfg.get("stop_on_oxide_clear", True))
    planned_end_time_min = max_time_min

    while state["time_min"] < max_time_min - 1e-12:
        run_etch_step(state, rate_table, plasma, time_step_min)
        if stop_on_oxide_clear and state["oxide_clear_time_min"] is not None:
            planned_end_time_min = min(max_time_min, state["oxide_clear_time_min"] * (1.0 + overetch_fraction))
        if state["time_min"] >= planned_end_time_min - 1e-12:
            break

    final_geometry = clone_geometry(state["geometry"])
    oxide_remaining, oxide_clear_pct = _oxide_clear_summary(final_geometry)
    clear_time = state["oxide_clear_time_min"]
    overetch_time = 0.0 if clear_time is None else max(0.0, state["time_min"] - clear_time)

    return {
        "mode": state["mode"],
        "final_geometry": final_geometry,
        "etch_time_min": float(state["time_min"]),
        "oxide_clear_time_min": None if clear_time is None else float(clear_time),
        "overetch_time_min": float(overetch_time),
        "oxide_clear_found": bool(clear_time is not None),
        "oxide_clear_pct": float(oxide_clear_pct),
        "oxide_remaining_nm_by_column": oxide_remaining.tolist(),
        "warnings": state["warnings"],
    }
