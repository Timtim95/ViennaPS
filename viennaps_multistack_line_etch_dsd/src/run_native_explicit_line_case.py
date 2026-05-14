from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_text, write_yaml
from native_runtime import apply_process_flux_engine, configure_viennaps_runtime
from native_profile_utils import write_pvd_collection

try:
    import viennaps as ps
except Exception as exc:  # pragma: no cover - depends on local ViennaPS install
    ps = None
    VIENNAPS_IMPORT_ERROR = str(exc)
else:
    VIENNAPS_IMPORT_ERROR = None


MATERIAL_COLORS = {
    "SILICON": "#7f8c8d",
    "OXIDE": "#2878b5",
    "SOC": "#7a4b2a",
    "SIARC": "#1b7f5a",
    "Polymer": "#d98841",
    "Mask": "#2c3e50",
}


def viennaps_required() -> Any:
    if ps is None:
        raise RuntimeError(
            "ViennaPS could not be imported for the native explicit line path. "
            "Install the matching bindings or make sure they are on PYTHONPATH. "
            f"Import error: {VIENNAPS_IMPORT_ERROR}"
        )
    return ps


def _select_case_config(config: dict[str, Any], case_id: str | None) -> tuple[dict[str, Any], dict[str, str]]:
    if not case_id:
        return config, {"case_id": "base", "description": "Base explicit-line config with no case override."}

    for case in config.get("sensitivity", {}).get("cases", []):
        if str(case.get("case_id")) == str(case_id):
            merged = deep_merge_dicts(config, case.get("overrides", {}))
            return merged, {
                "case_id": str(case.get("case_id")),
                "description": str(case.get("description", "")),
            }
    raise ValueError(f"Case `{case_id}` was not found in sensitivity.cases.")


def _material_enum(material_name: str) -> Any:
    module = viennaps_required()
    if not hasattr(module.Material, material_name):
        raise ValueError(f"ViennaPS Material enum does not contain `{material_name}`.")
    return getattr(module.Material, material_name)


def _plane_level_set(bounds: list[float], boundary_conditions: list[Any], grid_delta_nm: float, y_nm: float) -> Any:
    module = viennaps_required()
    level_set = module.ls.Domain(bounds, boundary_conditions, grid_delta_nm)
    module.ls.MakeGeometry(level_set, module.ls.Plane([0.0, float(y_nm)], [0.0, 1.0])).apply()
    return level_set


def _box_level_set(
    bounds: list[float],
    boundary_conditions: list[Any],
    grid_delta_nm: float,
    x_min_nm: float,
    y_min_nm: float,
    x_max_nm: float,
    y_max_nm: float,
) -> Any:
    module = viennaps_required()
    level_set = module.ls.Domain(bounds, boundary_conditions, grid_delta_nm)
    module.ls.MakeGeometry(
        level_set,
        module.ls.Box([float(x_min_nm), float(y_min_nm)], [float(x_max_nm), float(y_max_nm)]),
    ).apply()
    return level_set


def _mesh_nodes_dataframe(mesh: Any) -> pd.DataFrame:
    rows = []
    for node_id, node in enumerate(mesh.getNodes()):
        rows.append(
            {
                "node_id": int(node_id),
                "x_nm": float(node[0]),
                "y_nm": float(node[1]),
                "z_nm": float(node[2]),
            }
        )
    return pd.DataFrame(rows)


def _mesh_lines_dataframe(mesh: Any) -> pd.DataFrame:
    rows = []
    for line_id, line in enumerate(mesh.getLines()):
        rows.append(
            {
                "line_id": int(line_id),
                "start_node": int(line[0]),
                "end_node": int(line[1]),
            }
        )
    return pd.DataFrame(rows)


def _save_mesh_tables(mesh: Any, output_dir: Path, stem: str) -> None:
    save_dataframe(_mesh_nodes_dataframe(mesh), output_dir / f"{stem}_nodes.csv")
    save_dataframe(_mesh_lines_dataframe(mesh), output_dir / f"{stem}_lines.csv")


def _extract_material_name(material_obj: Any) -> str:
    material_text = str(material_obj)
    if material_text.startswith("Material('") and material_text.endswith("')"):
        return material_text[len("Material('") : -2]
    return material_text


def _build_material_legend(domain: Any, case_config: dict[str, Any]) -> list[dict[str, Any]]:
    material_map = domain.getMaterialMap()
    enum_to_label = {}
    for material_label, material_cfg in case_config.get("materials", {}).items():
        enum_to_label[str(material_cfg["material_enum"])] = str(material_label)

    legend: list[dict[str, Any]] = []
    seen_material_ids: set[int] = set()
    for idx in range(material_map.size()):
        material_id = int(material_map.getMaterialIdAtIdx(idx))
        if material_id in seen_material_ids:
            continue
        seen_material_ids.add(material_id)
        enum_name = _extract_material_name(material_map.getMaterialAtIdx(idx))
        display_label = enum_to_label.get(enum_name, enum_name)
        legend.append(
            {
                "material_id": material_id,
                "enum_name": enum_name,
                "label": display_label,
                "color": MATERIAL_COLORS.get(display_label, "#444444"),
            }
        )
    legend.sort(key=lambda item: item["material_id"])
    return legend


def _surface_material_ids(mesh: Any) -> list[int]:
    cell_data = mesh.getCellData()
    if cell_data.getScalarDataSize() == 0:
        return []
    label = str(cell_data.getScalarDataLabel(0))
    if label != "MaterialIds":
        return []
    return [int(round(value)) for value in cell_data.getScalarData(0)]


def _line_centers_nm(geometry_cfg: dict[str, Any]) -> list[float]:
    if "line_centers_nm" in geometry_cfg:
        centers = [float(center_nm) for center_nm in geometry_cfg["line_centers_nm"]]
        if not centers:
            raise ValueError("geometry.line_centers_nm must not be empty when provided.")
        return centers

    line_count = int(geometry_cfg.get("line_count", 1))
    if line_count < 1:
        raise ValueError("geometry.line_count must be at least 1.")

    line_pitch_nm = float(geometry_cfg.get("line_pitch_nm", geometry_cfg["domain_width_nm"]))
    line_center_nm = float(geometry_cfg.get("line_center_nm", 0.0))
    start_center_nm = line_center_nm - 0.5 * line_pitch_nm * float(line_count - 1)
    return [start_center_nm + float(index) * line_pitch_nm for index in range(line_count)]


def _plot_windows_nm(stack_summary: dict[str, Any], geometry_cfg: dict[str, Any]) -> dict[str, tuple[float, float]]:
    line_width_nm = float(geometry_cfg["line_width_nm"])
    line_pitch_nm = float(stack_summary["line_pitch_nm"])
    focus_center_nm = float(stack_summary["focus_center_nm"])
    focus_half_width_nm = max(120.0, 0.55 * line_pitch_nm)

    domain_left_nm = float(stack_summary["domain_left_nm"])
    domain_right_nm = float(stack_summary["domain_right_nm"])
    min_line_left_nm = min(float(window["left_nm"]) for window in stack_summary["line_windows_nm"])
    max_line_right_nm = max(float(window["right_nm"]) for window in stack_summary["line_windows_nm"])
    array_margin_nm = max(0.35 * line_pitch_nm, 0.5 * line_width_nm + 40.0)

    focus_window = (
        max(domain_left_nm, focus_center_nm - focus_half_width_nm),
        min(domain_right_nm, focus_center_nm + focus_half_width_nm),
    )
    array_window = (
        max(domain_left_nm, min_line_left_nm - array_margin_nm),
        min(domain_right_nm, max_line_right_nm + array_margin_nm),
    )
    full_window = (domain_left_nm, domain_right_nm)
    return {
        "focus": focus_window,
        "array": array_window,
        "full": full_window,
    }


def _save_mesh_plot(mesh: Any, output_path: Path, title: str, x_limits: tuple[float, float] | None = None) -> None:
    nodes = mesh.getNodes()
    lines = mesh.getLines()

    fig, ax = plt.subplots(figsize=(6, 8))
    for start_node, end_node in lines:
        x0, y0, _ = nodes[int(start_node)]
        x1, y1, _ = nodes[int(end_node)]
        ax.plot([x0, x1], [y0, y1], color="black", linewidth=0.7)

    if x_limits is not None:
        ax.set_xlim(*x_limits)

    y_values = [float(node[1]) for node in nodes]
    if y_values:
        y_min = min(y_values)
        y_max = max(y_values)
        padding = max(10.0, 0.05 * (y_max - y_min))
        ax.set_ylim(y_min - padding, y_max + padding)

    ax.set_aspect("equal")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_material_surface_plot(
    mesh: Any,
    output_path: Path,
    title: str,
    material_legend: list[dict[str, Any]],
    x_limits: tuple[float, float] | None = None,
) -> None:
    nodes = mesh.getNodes()
    lines = mesh.getLines()
    material_ids = _surface_material_ids(mesh)
    color_by_id = {entry["material_id"]: entry["color"] for entry in material_legend}
    fig, ax = plt.subplots(figsize=(7, 8))
    for line_id, (start_node, end_node) in enumerate(lines):
        material_id = material_ids[line_id] if line_id < len(material_ids) else None
        line_color = color_by_id.get(material_id, "#444444")
        x0, y0, _ = nodes[int(start_node)]
        x1, y1, _ = nodes[int(end_node)]
        ax.plot([x0, x1], [y0, y1], color=line_color, linewidth=1.2)

    if x_limits is not None:
        ax.set_xlim(*x_limits)

    y_values = [float(node[1]) for node in nodes]
    if y_values:
        y_min = min(y_values)
        y_max = max(y_values)
        padding = max(10.0, 0.05 * (y_max - y_min))
        ax.set_ylim(y_min - padding, y_max + padding)

    unique_legend_entries: dict[str, dict[str, Any]] = {}
    for entry in material_legend:
        unique_legend_entries.setdefault(entry["label"], entry)
    legend_handles = [
        Line2D([0], [0], color=entry["color"], linewidth=2.5, label=f"{entry['label']} ({entry['material_id']})")
        for entry in unique_legend_entries.values()
    ]
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper right", frameon=True)

    ax.set_aspect("equal")
    ax.set_xlabel("x (nm)")
    ax.set_ylabel("y (nm)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def build_explicit_line_stack(case_config: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    module = viennaps_required()
    geometry_cfg = case_config["geometry"]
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

    line_half_width_nm = 0.5 * float(geometry_cfg["line_width_nm"])
    line_centers_nm = _line_centers_nm(geometry_cfg)
    line_windows_nm = []
    for center_nm in line_centers_nm:
        line_left_nm = float(center_nm - line_half_width_nm)
        line_right_nm = float(center_nm + line_half_width_nm)
        if line_left_nm <= -domain_half_width_nm or line_right_nm >= domain_half_width_nm:
            raise ValueError(
                "Explicit native line extends beyond the simulation domain. "
                f"Line window {line_left_nm} to {line_right_nm} nm must stay inside "
                f"domain {-domain_half_width_nm} to {domain_half_width_nm} nm."
            )
        line_windows_nm.append({"center_nm": float(center_nm), "left_nm": line_left_nm, "right_nm": line_right_nm})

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
    for window in line_windows_nm:
        domain.insertNextLevelSetAsMaterial(
            _box_level_set(
                bounds,
                boundary_conditions,
                grid_delta_nm,
                float(window["left_nm"]),
                oxide_top_nm,
                float(window["right_nm"]),
                soc_top_nm,
            ),
            module.Material.C,
        )
    for window in line_windows_nm:
        domain.insertNextLevelSetAsMaterial(
            _box_level_set(
                bounds,
                boundary_conditions,
                grid_delta_nm,
                float(window["left_nm"]),
                soc_top_nm,
                float(window["right_nm"]),
                siarc_top_nm,
            ),
            module.Material.ARC,
        )

    # Follow the fluorocarbon examples by adding an explicit polymer top level-set.
    domain.duplicateTopLevelSet(module.Material.Polymer)

    focus_index = len(line_windows_nm) // 2

    stack_summary = {
        "domain_left_nm": float(-domain_half_width_nm),
        "domain_right_nm": float(domain_half_width_nm),
        "line_pitch_nm": float(geometry_cfg.get("line_pitch_nm", geometry_cfg["domain_width_nm"])),
        "line_count": int(len(line_windows_nm)),
        "line_centers_nm": [float(window["center_nm"]) for window in line_windows_nm],
        "line_windows_nm": line_windows_nm,
        "focus_center_nm": float(line_windows_nm[focus_index]["center_nm"]),
        "line_left_nm": float(line_windows_nm[focus_index]["left_nm"]),
        "line_right_nm": float(line_windows_nm[focus_index]["right_nm"]),
        "substrate_top_nm": float(substrate_top_nm),
        "oxide_top_nm": float(oxide_top_nm),
        "soc_top_nm": float(soc_top_nm),
        "siarc_top_nm": float(siarc_top_nm),
    }
    return domain, stack_summary


def build_fluorocarbon_parameters(case_config: dict[str, Any]) -> Any:
    module = viennaps_required()
    process_cfg = case_config["process"]
    material_cfg = case_config["materials"]

    parameters = module.FluorocarbonParameters()

    for _, cfg in material_cfg.items():
        material_params = module.FluorocarbonMaterialParameters()
        material_params.id = _material_enum(str(cfg["material_enum"]))
        for field_name, field_value in cfg.items():
            if field_name == "material_enum":
                continue
            if hasattr(material_params, field_name):
                setattr(material_params, field_name, float(field_value))
        parameters.addMaterial(material_params)

    parameters.ionFlux = float(process_cfg["ionFlux"])
    parameters.etchantFlux = float(process_cfg["etchantFlux"])
    parameters.polyFlux = float(process_cfg["passivationFlux"])
    parameters.etchStopDepth = float(process_cfg.get("etchStopDepth_nm", -1.0e6))
    parameters.Ions.meanEnergy = float(process_cfg["meanEnergy_eV"])
    parameters.Ions.sigmaEnergy = float(process_cfg["sigmaEnergy_eV"])
    parameters.Ions.exponent = float(process_cfg["ionExponent"])
    return parameters


def build_process(domain: Any, case_config: dict[str, Any]) -> Any:
    module = viennaps_required()
    solver_cfg = case_config["solver"]
    process_cfg = case_config["process"]
    configure_viennaps_runtime(module, solver_cfg)

    model = module.d2.FluorocarbonEtching(build_fluorocarbon_parameters(case_config))

    coverage = module.CoverageParameters()
    coverage.maxIterations = int(solver_cfg.get("coverage_max_iterations", 10))
    coverage.tolerance = float(solver_cfg.get("coverage_tolerance", 1.0e-4))

    ray = module.RayTracingParameters()
    ray.raysPerPoint = int(solver_cfg.get("rays_per_point", 100))
    if "max_reflections" in solver_cfg:
        ray.maxReflections = int(solver_cfg["max_reflections"])
    if "max_boundary_hits" in solver_cfg:
        ray.maxBoundaryHits = int(solver_cfg["max_boundary_hits"])

    advection = module.AdvectionParameters()
    advection.spatialScheme = module.util.convertSpatialScheme(str(solver_cfg["spatial_scheme"]))
    advection.temporalScheme = module.util.convertTemporalScheme(str(solver_cfg["temporal_scheme"]))
    advection.calculateIntermediateVelocities = bool(solver_cfg.get("calculate_intermediate_velocities", True))
    advection.velocityOutput = bool(solver_cfg.get("velocity_output", False))

    process = module.d2.Process()
    process.setDomain(domain)
    process.setProcessModel(model)
    process.setProcessDuration(float(process_cfg["duration_s"]))
    process.setParameters(coverage)
    process.setParameters(ray)
    process.setParameters(advection)
    apply_process_flux_engine(process, module, solver_cfg)
    return process


def run_native_explicit_line_case(config_path: Path, output_dir: Path, case_id: str | None = None) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)

    config = load_yaml(config_path)
    case_config, case_meta = _select_case_config(config, case_id)
    output_dir = ensure_directory(output_dir)

    domain, stack_summary = build_explicit_line_stack(case_config)
    process = build_process(domain, case_config)
    material_legend = _build_material_legend(domain, case_config)

    initial_surface = output_dir / "initial_surface_interfaces.vtp"
    final_surface = output_dir / "final_surface_interfaces.vtp"
    initial_hull = output_dir / "initial_hull"
    final_hull = output_dir / "final_hull"
    initial_volume = output_dir / "initial_volume"
    final_volume = output_dir / "final_volume"
    initial_volume_file = output_dir / "initial_volume_volume.vtu"
    final_volume_file = output_dir / "final_volume_volume.vtu"

    domain.saveSurfaceMesh(str(initial_surface), True)
    domain.saveHullMesh(str(initial_hull), 0.0)
    domain.saveVolumeMesh(str(initial_volume))
    _save_mesh_tables(domain.getSurfaceMesh(), output_dir, "initial_surface_mesh")
    _save_mesh_tables(domain.getHullMesh(0.0), output_dir, "initial_hull_mesh")
    plot_windows = _plot_windows_nm(stack_summary, case_config["geometry"])
    focus_x_limits = plot_windows["focus"]
    array_x_limits = plot_windows["array"]
    _save_mesh_plot(
        domain.getSurfaceMesh(),
        output_dir / "initial_surface_plot.png",
        "Initial native interfaces (center line focus)",
        x_limits=focus_x_limits,
    )
    _save_mesh_plot(
        domain.getHullMesh(0.0),
        output_dir / "initial_hull_plot.png",
        "Initial native exposed profile (center line focus)",
        x_limits=focus_x_limits,
    )
    _save_material_surface_plot(
        domain.getSurfaceMesh(),
        output_dir / "initial_surface_materials.png",
        "Initial native interfaces by material (line array view)",
        material_legend=material_legend,
        x_limits=array_x_limits,
    )
    _save_material_surface_plot(
        domain.getSurfaceMesh(),
        output_dir / "initial_surface_materials_zoom.png",
        "Initial native interfaces by material (center line focus)",
        material_legend=material_legend,
        x_limits=focus_x_limits,
    )

    process.apply()

    domain.saveSurfaceMesh(str(final_surface), True)
    domain.saveHullMesh(str(final_hull), 0.0)
    domain.saveVolumeMesh(str(final_volume))
    _save_mesh_tables(domain.getSurfaceMesh(), output_dir, "final_surface_mesh")
    _save_mesh_tables(domain.getHullMesh(0.0), output_dir, "final_hull_mesh")
    surface_collection = output_dir / "native_surface_timeseries.pvd"
    hull_collection = output_dir / "native_hull_timeseries.pvd"
    volume_collection = output_dir / "native_volume_timeseries.pvd"
    write_pvd_collection(surface_collection, [(0.0, initial_surface), (float(case_config["process"]["duration_s"]), final_surface)])
    write_pvd_collection(
        hull_collection,
        [(0.0, initial_hull.with_suffix(".vtp")), (float(case_config["process"]["duration_s"]), final_hull.with_suffix(".vtp"))],
    )
    write_pvd_collection(
        volume_collection,
        [(0.0, initial_volume_file), (float(case_config["process"]["duration_s"]), final_volume_file)],
    )
    _save_mesh_plot(
        domain.getSurfaceMesh(),
        output_dir / "final_surface_plot.png",
        "Final native interfaces (center line focus)",
        x_limits=focus_x_limits,
    )
    _save_mesh_plot(
        domain.getHullMesh(0.0),
        output_dir / "final_hull_plot.png",
        "Final native exposed profile (center line focus)",
        x_limits=focus_x_limits,
    )
    _save_material_surface_plot(
        domain.getSurfaceMesh(),
        output_dir / "final_surface_materials.png",
        "Final native interfaces by material (line array view)",
        material_legend=material_legend,
        x_limits=array_x_limits,
    )
    _save_material_surface_plot(
        domain.getSurfaceMesh(),
        output_dir / "final_surface_materials_zoom.png",
        "Final native interfaces by material (center line focus)",
        material_legend=material_legend,
        x_limits=focus_x_limits,
    )
    write_yaml({"materials": material_legend}, output_dir / "material_id_legend.yaml")

    summary = {
        "case_id": case_meta["case_id"],
        "case_description": case_meta["description"],
        "provenance": {
            "mode": "native_viennaps",
            "source_plot_function": "run_native_explicit_line_case._save_material_surface_plot",
            "etch_evolution_function": "run_native_explicit_line_case.run_native_explicit_line_case",
            "process_model_name": "ps.d2.FluorocarbonEtching",
            "used_ps_domain": True,
            "used_ps_process": True,
            "called_process_apply": True,
            "called_save_surface_mesh": True,
            "called_save_hull_mesh": True,
            "called_save_volume_mesh": True,
            "primary_profile_outputs": [
                str(final_surface.resolve()),
                str(final_hull.with_suffix(".vtp").resolve()),
                str(final_volume_file.resolve()),
            ],
        },
        "geometry": case_config["geometry"],
        "stack": case_config["stack"],
        "stack_summary": stack_summary,
        "process": case_config["process"],
        "materials": case_config["materials"],
        "solver": case_config["solver"],
        "materials_in_domain": [str(material) for material in domain.getMaterialsInDomain()],
        "outputs": {
            "initial_surface_interfaces": str(initial_surface.resolve()),
            "final_surface_interfaces": str(final_surface.resolve()),
            "initial_hull": str(initial_hull.with_suffix(".vtp").resolve()),
            "final_hull": str(final_hull.with_suffix(".vtp").resolve()),
            "initial_volume": str(initial_volume_file.resolve()),
            "final_volume": str(final_volume_file.resolve()),
            "native_surface_timeseries": str(surface_collection.resolve()),
            "native_hull_timeseries": str(hull_collection.resolve()),
            "native_volume_timeseries": str(volume_collection.resolve()),
            "initial_surface_plot": str((output_dir / "initial_surface_plot.png").resolve()),
            "final_surface_plot": str((output_dir / "final_surface_plot.png").resolve()),
            "initial_hull_plot": str((output_dir / "initial_hull_plot.png").resolve()),
            "final_hull_plot": str((output_dir / "final_hull_plot.png").resolve()),
            "initial_surface_materials_plot": str((output_dir / "initial_surface_materials.png").resolve()),
            "final_surface_materials_plot": str((output_dir / "final_surface_materials.png").resolve()),
            "initial_surface_materials_zoom_plot": str((output_dir / "initial_surface_materials_zoom.png").resolve()),
            "final_surface_materials_zoom_plot": str((output_dir / "final_surface_materials_zoom.png").resolve()),
            "material_id_legend": str((output_dir / "material_id_legend.yaml").resolve()),
        },
        "notes": [
            "This is a native ViennaPS explicit line-tone line-array stack, not a trench/opening primitive.",
            "The protected features are 80 nm SiARC/SOC lines over oxide on silicon, with exposed field on both sides of each line.",
            "The array view plots show neighboring lines so the geometry reads as a line/space pattern instead of an isolated pillar.",
            "Use the VTU volume mesh for filled stack visualization in ParaView and the material plot PNGs for a quick stack sanity check.",
        ],
    }
    write_yaml(summary, output_dir / "native_explicit_line_summary.yaml")
    write_text(
        "\n".join(
            [
                f"case_id: {summary['case_id']}",
                f"description: {summary['case_description']}",
                "mode: native_viennaps",
                "process_model_name: ps.d2.FluorocarbonEtching",
                "process_apply_called: True",
                f"process_duration_s: {case_config['process']['duration_s']}",
                f"line centers nm: {stack_summary['line_centers_nm']}",
                f"focus line window nm: {stack_summary['line_left_nm']} to {stack_summary['line_right_nm']}",
                f"stack tops nm: substrate={stack_summary['substrate_top_nm']}, oxide={stack_summary['oxide_top_nm']}, SOC={stack_summary['soc_top_nm']}, SiARC={stack_summary['siarc_top_nm']}",
                f"materials_in_domain: {', '.join(summary['materials_in_domain'])}",
                f"final_surface_interfaces: {summary['outputs']['final_surface_interfaces']}",
                f"final_volume: {summary['outputs']['final_volume']}",
                f"final_hull_plot: {summary['outputs']['final_hull_plot']}",
                f"final_surface_materials_plot: {summary['outputs']['final_surface_materials_plot']}",
                f"native_surface_timeseries: {summary['outputs']['native_surface_timeseries']}",
            f"native_volume_timeseries: {summary['outputs']['native_volume_timeseries']}",
        ]
        ),
        output_dir / "native_explicit_line_log.txt",
    )

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a native ViennaPS explicit line-tone fluorocarbon etch case.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "config" / "native_explicit_line_stack.yaml"),
        help="Path to the explicit native line-stack config YAML.",
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default="baseline",
        help="Case id from sensitivity.cases. Use an empty string to run the base config.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "runs" / "native_explicit_line_baseline"),
        help="Output directory for meshes, plots, and exported tables.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    case_id = args.case_id.strip() if args.case_id is not None else None
    if case_id == "":
        case_id = None
    summary = run_native_explicit_line_case(Path(args.config), Path(args.output_dir), case_id=case_id)
    print(f"Native explicit line case completed: {summary['case_id']}")
    print(f"Final hull plot: {summary['outputs']['final_hull_plot']}")


if __name__ == "__main__":
    main()
