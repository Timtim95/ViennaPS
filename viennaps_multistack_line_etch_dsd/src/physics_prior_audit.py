from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .io_utils import PROJECT_ROOT, ensure_directory, save_dataframe, write_json, write_yaml
    from .material_database import (
        load_material_database,
        material_summary_dataframe,
        validate_material_database,
    )
    from .plasma_state import load_process_cfg_from_native_config, plasma_state_from_native_process
    from .physics_confidence import confidence_records_dataframe, default_physics_confidence
    from .sputter_yield import load_srim_yield_table, summarize_srim_table, validate_srim_yield_table
    from .surface_kinetics import estimate_surface_flux_balance
except ImportError:  # pragma: no cover
    from io_utils import PROJECT_ROOT, ensure_directory, save_dataframe, write_json, write_yaml
    from material_database import (
        load_material_database,
        material_summary_dataframe,
        validate_material_database,
    )
    from plasma_state import load_process_cfg_from_native_config, plasma_state_from_native_process
    from physics_confidence import confidence_records_dataframe, default_physics_confidence
    from sputter_yield import load_srim_yield_table, summarize_srim_table, validate_srim_yield_table
    from surface_kinetics import estimate_surface_flux_balance


def run_physics_prior_audit(args: argparse.Namespace) -> dict[str, Path]:
    output_dir = ensure_directory(args.output_dir)
    material_db = load_material_database(args.material_database)
    material_summary = material_summary_dataframe(material_db)
    material_issues = validate_material_database(material_db)

    srim_df = load_srim_yield_table(args.srim_csv)
    srim_summary = summarize_srim_table(srim_df)
    srim_issues = validate_srim_yield_table(srim_df)

    process_cfg = load_process_cfg_from_native_config(args.native_config)
    plasma_state = plasma_state_from_native_process(process_cfg, source=f"native_config:{args.native_config}")

    balance_rows: list[dict[str, Any]] = []
    for material in args.materials:
        balance = estimate_surface_flux_balance(plasma_state, material, material_db)
        row = {
            "material": material,
            **{f"input_{k}": v for k, v in balance["inputs"].items()},
            **{f"component_{k}": v for k, v in balance["components"].items()},
            **{f"index_{k}": v for k, v in balance["indices"].items()},
        }
        balance_rows.append(row)
    balance_df = pd.DataFrame(balance_rows)

    material_summary_csv = output_dir / "material_database_summary.csv"
    material_issues_json = output_dir / "material_database_validation.json"
    srim_summary_csv = output_dir / "srim_table_summary.csv"
    srim_issues_json = output_dir / "srim_table_validation.json"
    plasma_state_yaml = output_dir / "plasma_state_prior.yaml"
    surface_balance_csv = output_dir / "surface_balance_priors.csv"
    confidence_csv = output_dir / "physics_confidence.csv"
    manifest_yaml = output_dir / "physics_prior_manifest.yaml"

    save_dataframe(material_summary, material_summary_csv)
    write_json(material_issues, material_issues_json)
    save_dataframe(srim_summary, srim_summary_csv)
    write_json(srim_issues, srim_issues_json)
    write_yaml(plasma_state, plasma_state_yaml)
    save_dataframe(balance_df, surface_balance_csv)
    save_dataframe(
        confidence_records_dataframe(
            {
                "material_database": default_physics_confidence(
                    "prior",
                    notes=["Material records are traceable priors unless marked as measured or fitted."],
                ),
                "srim_table": default_physics_confidence(
                    "placeholder" if srim_df.empty else "imported_model",
                    notes=["SRIM/TRIM sputter tables are ballistic sputter priors, not fluorocarbon chemistry models."],
                ),
                "plasma_state": default_physics_confidence(
                    "prior",
                    notes=["Reduced plasma state is a bridge from effective process inputs to native ViennaPS knobs."],
                ),
                "surface_balance": default_physics_confidence(
                    "prior",
                    notes=["Surface balance is explanatory and not geometry forcing."],
                ),
            }
        ),
        confidence_csv,
    )

    manifest = {
        "mode": "physics_prior_audit",
        "material_database": str(Path(args.material_database).resolve()),
        "srim_csv": str(Path(args.srim_csv).resolve()),
        "native_config": str(Path(args.native_config).resolve()),
        "outputs": {
            "material_summary_csv": str(material_summary_csv.resolve()),
            "material_issues_json": str(material_issues_json.resolve()),
            "srim_summary_csv": str(srim_summary_csv.resolve()),
            "srim_issues_json": str(srim_issues_json.resolve()),
            "plasma_state_yaml": str(plasma_state_yaml.resolve()),
            "surface_balance_csv": str(surface_balance_csv.resolve()),
            "physics_confidence_csv": str(confidence_csv.resolve()),
        },
        "guardrails": [
            "Physics priors are not validated truth.",
            "Empty SRIM templates are expected until populated from traceable SRIM/TRIM or measured data.",
            "Surface-balance outputs are reduced calibration priors, not geometry forcing.",
        ],
    }
    write_yaml(manifest, manifest_yaml)
    return {
        "manifest_yaml": manifest_yaml,
        "material_summary_csv": material_summary_csv,
        "srim_summary_csv": srim_summary_csv,
        "surface_balance_csv": surface_balance_csv,
        "physics_confidence_csv": confidence_csv,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build standard material/SRIM/plasma-state physics-prior audit outputs.")
    parser.add_argument("--material-database", type=Path, default=PROJECT_ROOT / "config" / "material_database.yaml")
    parser.add_argument("--srim-csv", type=Path, default=PROJECT_ROOT / "data" / "srim" / "srim_yield_template.csv")
    parser.add_argument("--native-config", type=Path, default=PROJECT_ROOT / "config" / "native_pcm_transport.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "physics_priors" / "baseline")
    parser.add_argument("--materials", nargs="+", default=["SiO2", "Si", "SOC", "SiARC", "Polymer"])
    return parser


def main() -> None:
    outputs = run_physics_prior_audit(build_arg_parser().parse_args())
    print("Physics prior audit complete:")
    for key, path in outputs.items():
        print(f"  {key}: {path.resolve()}")


if __name__ == "__main__":
    main()
