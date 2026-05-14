from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import ensure_directory, load_yaml, save_dataframe, write_text
from run_native_oxide_only_proof import run_native_oxide_only_proof


def run_sensitivity(config_path: Path, output_root: Path, results_dir: Path) -> dict[str, Path]:
    config = load_yaml(config_path)
    cases = config.get("sensitivity", {}).get("cases", [])
    if not cases:
        raise ValueError(f"No sensitivity.cases found in {config_path}")

    output_root = ensure_directory(output_root)
    results_dir = ensure_directory(results_dir)

    summary_rows: list[dict[str, Any]] = []
    note_lines = [
        "Native ViennaPS oxide-only proof sensitivity sweep",
        "All cases are real ps.Domain + ps.d2.Process + process.apply() runs.",
        "These runs are intended to prove native profile sensitivity before reintroducing multilayer selectivity.",
        "",
    ]

    for case in cases:
        case_id = str(case["case_id"])
        summary = run_native_oxide_only_proof(config_path, output_root / case_id, case_id=case_id)
        metrics = dict(summary["metrics"])
        summary_rows.append(
            {
                "case_id": case_id,
                "description": str(case.get("description", "")),
                "mode": str(metrics.get("mode")),
                "process_model_name": str(metrics.get("process_model_name")),
                "process_apply_called": bool(metrics.get("process_apply_called")),
                "meanEnergy_eV": float(metrics.get("meanEnergy_eV", 0.0)),
                "sigmaEnergy_eV": float(metrics.get("sigmaEnergy_eV", 0.0)),
                "ionFlux": float(metrics.get("ionFlux", 0.0)),
                "etchantFlux": float(metrics.get("etchantFlux", 0.0)),
                "passivationFlux": float(metrics.get("passivationFlux", 0.0)),
                "oxide_etch_rate_A_per_s": float(metrics.get("oxide_etch_rate_A_per_s", 0.0)),
                "oxide_removed_avg_nm": float(metrics.get("oxide_removed_avg_nm", 0.0)),
                "oxide_field_remaining_nm": float(metrics.get("oxide_field_remaining_nm", 0.0)),
                "line_width_top_nm": float(metrics.get("line_width_top_nm", 0.0)),
                "line_width_bottom_nm": float(metrics.get("line_width_bottom_nm", 0.0)),
                "line_width_field_floor_nm": float(metrics.get("line_width_field_floor_nm", 0.0)),
                "sidewall_angle_deg": float(metrics.get("sidewall_angle_deg", 0.0)),
                "bow_nm": float(metrics.get("bow_nm", 0.0)),
                "silicon_field_recess_nm": float(metrics.get("silicon_field_recess_nm", 0.0)),
                "energy_flux_proxy_eV_flux": float(metrics.get("energy_flux_proxy_eV_flux", 0.0)),
                "etchant_to_ion_flux_ratio": float(metrics.get("etchant_to_ion_flux_ratio", 0.0)),
                "passivation_to_ion_flux_ratio": float(metrics.get("passivation_to_ion_flux_ratio", 0.0)),
                "directionality_proxy": float(metrics.get("directionality_proxy", 0.0)),
                "profile_metrics_csv": str(summary["outputs"]["profile_metrics_csv"]),
                "final_surface_plot": str(summary["outputs"]["final_stripped_surface_materials_plot"]),
                "final_surface_focus_plot": str(summary["outputs"]["final_stripped_surface_materials_focus_plot"]),
                "final_volume_vtu": str(summary["outputs"]["final_stripped_volume"]),
            }
        )
        note_lines.append(f"{case_id}: {case.get('description', '')}")

    summary_path = results_dir / "native_oxide_only_sensitivity.csv"
    save_dataframe(pd.DataFrame(summary_rows), summary_path)
    write_text("\n".join(note_lines), results_dir / "native_oxide_only_sensitivity_notes.txt")
    return {
        "summary": summary_path,
        "notes": results_dir / "native_oxide_only_sensitivity_notes.txt",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the native ViennaPS oxide-only proof sensitivity sweep.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "config" / "native_oxide_only_proof.yaml"),
        help="Path to the native oxide-only proof config YAML.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "runs" / "native_oxide_only_sensitivity"),
        help="Per-case output root directory.",
    )
    parser.add_argument(
        "--results",
        type=str,
        default=str(ROOT / "results" / "native_oxide_only_sensitivity"),
        help="Results directory for the sweep summary.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    outputs = run_sensitivity(Path(args.config), Path(args.output_root), Path(args.results))
    print(f"Native oxide-only sensitivity summary: {outputs['summary']}")
    print(f"Notes: {outputs['notes']}")


if __name__ == "__main__":
    main()
