from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from geometry_builder import build_initial_geometry, load_geometry_config
from io_utils import ensure_directory, load_yaml, parse_bool_or_auto, save_dataframe, write_profile_csv, write_text, write_yaml
from metrics import compute_profile_metrics
from process_surrogate import derive_plasma_parameters, generate_iadf, generate_iedf, material_rate_table
from viennaps_adapter import simulate_profile_evolution, viennaps_status_message, write_vtp


def center_recipe() -> dict[str, float]:
    return {
        "N2": 10.0,
        "CHF3_CF4_ratio": 1.25,
        "RF_power": 600.0,
        "pressure_mTorr": 25.0,
        "Ar": 55.0,
        "bias": 55.0,
    }


def _coerce_recipe(record: dict[str, Any]) -> dict[str, float]:
    required = ["N2", "CHF3_CF4_ratio", "RF_power", "pressure_mTorr", "Ar", "bias"]
    return {name: float(record[name]) for name in required}


def load_recipe(recipe_path: Path | None, run_id: str | None = None) -> dict[str, float]:
    if recipe_path is None:
        return center_recipe()

    if recipe_path.suffix.lower() in {".yaml", ".yml"}:
        return _coerce_recipe(load_yaml(recipe_path))

    if recipe_path.suffix.lower() == ".csv":
        df = pd.read_csv(recipe_path)
        if run_id is not None and "run_id" in df.columns:
            matches = df[df["run_id"].astype(str) == str(run_id)]
            if not matches.empty:
                return _coerce_recipe(matches.iloc[0].to_dict())
        return _coerce_recipe(df.iloc[0].to_dict())

    raise ValueError(f"Unsupported recipe file format: {recipe_path}")


def save_distribution_plot(df: pd.DataFrame, x_col: str, y_col: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df[x_col], df[y_col])
    ax.set_title(title)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _format_log_section(title: str, data: dict[str, Any]) -> str:
    dumped = yaml.safe_dump(data, sort_keys=False).strip()
    return f"{title}\n{dumped}\n"


def run_case(
    recipe: dict[str, float] | None = None,
    run_id: str = "center",
    output_dir: Path | None = None,
    geometry_path: Path | None = None,
    rates_path: Path | None = None,
    coeffs_path: Path | None = None,
    use_viennaps: str | bool = "auto",
    plot: bool = True,
) -> dict[str, Any]:
    output_dir = ensure_directory(output_dir or ROOT / "runs" / f"run_{run_id}")
    geometry_path = geometry_path or ROOT / "config" / "base_geometry.yaml"
    rates_path = rates_path or ROOT / "config" / "material_rates.yaml"
    coeffs_path = coeffs_path or ROOT / "config" / "model_coefficients.yaml"
    recipe = center_recipe() if recipe is None else _coerce_recipe(recipe)

    geometry_cfg = load_geometry_config(geometry_path)
    rate_cfg = load_yaml(rates_path)
    coeffs = load_yaml(coeffs_path)

    initial_geometry = build_initial_geometry(geometry_cfg)
    write_vtp(initial_geometry, output_dir / "initial_profile.vtp")
    write_profile_csv(initial_geometry, output_dir / "initial_profile.csv")

    plasma = derive_plasma_parameters(recipe, coeffs)
    iedf_df = generate_iedf(plasma)
    iadf_df = generate_iadf(plasma)
    effective_rates = material_rate_table(recipe, plasma, rate_cfg)

    simulation_result = simulate_profile_evolution(
        initial_geometry=initial_geometry,
        simulation_cfg=geometry_cfg["simulation"],
        rate_table=effective_rates,
        plasma=plasma,
        use_viennaps=use_viennaps,
    )
    final_geometry = simulation_result["final_geometry"]
    write_vtp(final_geometry, output_dir / "final_profile.vtp")
    write_profile_csv(final_geometry, output_dir / "final_profile.csv")

    metrics = compute_profile_metrics(initial_geometry, final_geometry, recipe, plasma, coeffs)
    metrics_row = {
        "run_id": run_id,
        **recipe,
        "selected_mode": simulation_result["mode"],
        "etch_time_min": simulation_result["etch_time_min"],
        "oxide_clear_time_min": simulation_result["oxide_clear_time_min"],
        "overetch_time_min": simulation_result["overetch_time_min"],
        "oxide_clear_found": simulation_result["oxide_clear_found"],
        **metrics,
    }

    write_yaml(recipe, output_dir / "recipe.yaml")
    write_yaml(plasma, output_dir / "derived_plasma.yaml")
    write_yaml(effective_rates, output_dir / "material_rates_effective.yaml")
    save_dataframe(iedf_df, output_dir / "iedf.csv")
    save_dataframe(iadf_df, output_dir / "iadf.csv")
    save_dataframe(pd.DataFrame([metrics_row]), output_dir / "profile_metrics.csv")

    fallback_initial_df = pd.DataFrame(initial_geometry["material_map"])
    fallback_final_df = pd.DataFrame(final_geometry["material_map"])
    save_dataframe(fallback_initial_df, output_dir / "fallback_initial_material_map.csv")
    save_dataframe(fallback_final_df, output_dir / "fallback_final_material_map.csv")

    if plot:
        save_distribution_plot(iedf_df, "energy_eV", "probability_density", "Surrogate IEDF", output_dir / "iedf.png")
        save_distribution_plot(iadf_df, "angle_deg", "probability_density", "Surrogate IADF", output_dir / "iadf.png")

    normalized_factors = {
        "RF_norm": plasma["RF_norm"],
        "pressure_norm": plasma["pressure_norm"],
        "Ar_norm": plasma["Ar_norm"],
        "bias_norm": plasma["bias_norm"],
        "N2_norm": plasma["N2_norm"],
        "ratio_norm": plasma["ratio_norm"],
    }
    log_sections = [
        _format_log_section("recipe", recipe),
        _format_log_section("normalized_factors", normalized_factors),
        _format_log_section("derived_plasma_parameters", plasma),
        _format_log_section("effective_material_rates_nm_per_min", effective_rates),
        _format_log_section(
            "simulation_summary",
            {
                "selected_mode": simulation_result["mode"],
                "etch_time_min": simulation_result["etch_time_min"],
                "oxide_clear_time_min": simulation_result["oxide_clear_time_min"],
                "overetch_time_min": simulation_result["overetch_time_min"],
                "oxide_clear_found": simulation_result["oxide_clear_found"],
                "oxide_clear_pct": metrics["oxide_clear_pct"],
                "viennaps_status": viennaps_status_message(),
                "warnings": simulation_result["warnings"],
            },
        ),
        _format_log_section("metrics_summary", metrics),
    ]
    write_text("\n".join(log_sections), output_dir / "log.txt")

    return {
        "output_dir": str(output_dir),
        "recipe": recipe,
        "plasma": plasma,
        "effective_rates": effective_rates,
        "metrics": metrics_row,
        "simulation_result": simulation_result,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one multistack line etch case.")
    parser.add_argument("--recipe", type=str, default=None, help="Optional recipe YAML or CSV path.")
    parser.add_argument("--run-id", type=str, default="center")
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "runs" / "run_center"))
    parser.add_argument("--geometry", type=str, default=str(ROOT / "config" / "base_geometry.yaml"))
    parser.add_argument("--rates", type=str, default=str(ROOT / "config" / "material_rates.yaml"))
    parser.add_argument("--coeffs", type=str, default=str(ROOT / "config" / "model_coefficients.yaml"))
    parser.add_argument("--use-viennaps", type=str, default="auto", choices=["true", "false", "auto"])
    parser.add_argument("--plot", type=str, default="true", choices=["true", "false"])
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    recipe = load_recipe(Path(args.recipe), run_id=args.run_id) if args.recipe else center_recipe()
    result = run_case(
        recipe=recipe,
        run_id=args.run_id,
        output_dir=Path(args.output_dir),
        geometry_path=Path(args.geometry),
        rates_path=Path(args.rates),
        coeffs_path=Path(args.coeffs),
        use_viennaps=parse_bool_or_auto(args.use_viennaps),
        plot=bool(parse_bool_or_auto(args.plot)),
    )
    print(f"Completed run {args.run_id} in mode {result['simulation_result']['mode']}")
    print(f"Results written to {result['output_dir']}")


if __name__ == "__main__":
    main()
