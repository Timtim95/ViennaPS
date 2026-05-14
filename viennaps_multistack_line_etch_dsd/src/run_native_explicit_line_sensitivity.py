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
from run_native_explicit_line_case import run_native_explicit_line_case


def run_sensitivity(config_path: Path, output_root: Path, results_dir: Path) -> dict[str, Path]:
    config = load_yaml(config_path)
    cases = config.get("sensitivity", {}).get("cases", [])
    if not cases:
        raise ValueError(f"No sensitivity.cases found in {config_path}")

    output_root = ensure_directory(output_root)
    results_dir = ensure_directory(results_dir)

    summary_rows: list[dict[str, Any]] = []
    expectation_lines: list[str] = []

    for case in cases:
        case_id = str(case["case_id"])
        summary = run_native_explicit_line_case(config_path, output_root / case_id, case_id=case_id)
        summary_rows.append(
            {
                "case_id": case_id,
                "description": str(case.get("description", "")),
                "ionFlux": float(summary["process"]["ionFlux"]),
                "etchantFlux": float(summary["process"]["etchantFlux"]),
                "passivationFlux": float(summary["process"]["passivationFlux"]),
                "meanEnergy_eV": float(summary["process"]["meanEnergy_eV"]),
                "sigmaEnergy_eV": float(summary["process"]["sigmaEnergy_eV"]),
                "duration_s": float(summary["process"]["duration_s"]),
                "output_dir": str((output_root / case_id).resolve()),
                "final_hull_plot": summary["outputs"]["final_hull_plot"],
            }
        )
        expectation_lines.append(f"{case_id}: {case.get('description', '')}")

    summary_path = results_dir / "native_explicit_line_sensitivity.csv"
    save_dataframe(pd.DataFrame(summary_rows), summary_path)
    write_text(
        "\n".join(
            [
                "Native ViennaPS explicit line-tone sensitivity sweep",
                "These cases use the same 80 nm protected line with field exposed on both sides.",
                "Each case is a real ViennaPS fluorocarbon process run, not a fallback-emulator render.",
                "",
                *expectation_lines,
            ]
        ),
        results_dir / "native_explicit_line_sensitivity_notes.txt",
    )

    return {
        "summary": summary_path,
        "notes": results_dir / "native_explicit_line_sensitivity_notes.txt",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the native explicit line-tone ViennaPS sensitivity sweep.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "config" / "native_explicit_line_stack.yaml"),
        help="Path to the explicit native line-stack config YAML.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "runs" / "native_explicit_line_sensitivity"),
        help="Per-case output root directory.",
    )
    parser.add_argument(
        "--results",
        type=str,
        default=str(ROOT / "results" / "native_explicit_line_sensitivity"),
        help="Results directory for the sweep summary.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    outputs = run_sensitivity(Path(args.config), Path(args.output_root), Path(args.results))
    print(f"Native explicit line sensitivity summary: {outputs['summary']}")
    print(f"Notes: {outputs['notes']}")


if __name__ == "__main__":
    main()
