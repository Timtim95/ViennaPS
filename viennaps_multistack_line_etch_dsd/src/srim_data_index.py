from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .io_utils import PROJECT_ROOT, ensure_directory, load_yaml, save_dataframe, write_yaml
except ImportError:  # pragma: no cover
    from io_utils import PROJECT_ROOT, ensure_directory, load_yaml, save_dataframe, write_yaml


DEFAULT_PATHS = PROJECT_ROOT / "config" / "external_data_paths.yaml"
SRIM_OUTPUT_HINTS = [
    "sputter",
    "yield",
    "e2recoil",
    "ioniz",
    "phonon",
    "range",
    "vacancy",
    "transmit",
    "backscat",
    "trim",
]


def scan_srim_paths(config_path: Path | str = DEFAULT_PATHS) -> tuple[pd.DataFrame, dict[str, Any]]:
    config = load_yaml(config_path)
    srim_cfg = config.get("srim", {})
    roots = [Path(path) for path in srim_cfg.get("output_roots", [])]
    install_roots = [Path(path) for path in srim_cfg.get("install_or_data_roots", [])]
    patterns = list(srim_cfg.get("expected_output_patterns", ["*"]))
    install_markers = set(str(marker).lower() for marker in srim_cfg.get("known_srim_install_markers", []))

    rows: list[dict[str, Any]] = []
    for root_type, root_list in [("output_root", roots), ("install_or_data_root", install_roots)]:
        for root in root_list:
            if not root.exists():
                rows.append(
                    {
                        "root_type": root_type,
                        "root": str(root),
                        "path": str(root),
                        "name": root.name,
                        "suffix": "",
                        "size_bytes": None,
                        "last_modified": None,
                        "classification": "missing_root",
                        "import_candidate": False,
                        "notes": "Configured root does not exist.",
                    }
                )
                continue
            seen: set[Path] = set()
            for pattern in patterns:
                for path in root.rglob(pattern):
                    if not path.is_file() or path in seen:
                        continue
                    seen.add(path)
                    classification, candidate, notes = classify_srim_file(path, install_markers)
                    rows.append(
                        {
                            "root_type": root_type,
                            "root": str(root),
                            "path": str(path),
                            "name": path.name,
                            "suffix": path.suffix.lower(),
                            "size_bytes": int(path.stat().st_size),
                            "last_modified": pd.Timestamp(path.stat().st_mtime, unit="s").isoformat(),
                            "classification": classification,
                            "import_candidate": candidate,
                            "notes": notes,
                        }
                    )
    df = pd.DataFrame(rows)
    summary = summarize_scan(df, config)
    return df, summary


def classify_srim_file(path: Path, install_markers: set[str]) -> tuple[str, bool, str]:
    name_lower = path.name.lower()
    stem_lower = path.stem.lower()
    parent_parts = {part.lower() for part in path.parts}
    if name_lower in install_markers:
        return "srim_install_marker", False, "SRIM install/data file, not a generated sputter-yield table."
    if name_lower in {"trimauto.txt", "trim1.dat", "trim2.dat"} or "srim tools" in parent_parts:
        return "srim_install_or_example_file", False, "SRIM tool/install file; not a target-specific generated sputter-yield table."
    if path.suffix.lower() in {".bmp", ".gif", ".ico", ".ttf", ".bin"}:
        return "srim_install_asset", False, "SRIM asset/binary file."
    if any(hint in stem_lower for hint in SRIM_OUTPUT_HINTS):
        candidate = path.suffix.lower() in {".csv", ".txt", ".dat", ".out"}
        return (
            "possible_srim_output",
            candidate,
            "Potential SRIM/TRIM output; inspect/convert before importing." if candidate else "Possible output but not directly importable.",
        )
    if path.suffix.lower() == ".rtf":
        return "documentation_or_placeholder", False, "RTF file; likely documentation/placeholder unless manually exported data."
    return "unclassified", False, "No SRIM output naming hint detected."


def summarize_scan(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    if df.empty:
        return {
            "mode": "srim_data_index",
            "file_count": 0,
            "import_candidate_count": 0,
            "classifications": {},
            "recommendation": "No files found under configured SRIM paths.",
        }
    classification_counts = df["classification"].value_counts(dropna=False).to_dict()
    candidate_count = int(df["import_candidate"].astype(bool).sum())
    recommendation = (
        "Import candidates found; inspect them before converting to project SRIM schema."
        if candidate_count
        else "No generated SRIM sputter-yield import candidates found yet. Run/export TRIM tables into C:\\SRIM Outputs."
    )
    return {
        "mode": "srim_data_index",
        "config": str(Path(DEFAULT_PATHS).resolve()),
        "file_count": int(len(df)),
        "import_candidate_count": candidate_count,
        "classifications": {str(key): int(value) for key, value in classification_counts.items()},
        "recommendation": recommendation,
        "canonical_project_table_dir": config.get("srim", {}).get("canonical_project_table_dir", "data/srim"),
    }


def write_srim_index_outputs(config_path: Path | str, output_dir: Path | str) -> dict[str, str]:
    output = ensure_directory(output_dir)
    df, summary = scan_srim_paths(config_path)
    index_csv = output / "srim_file_index.csv"
    candidates_csv = output / "srim_import_candidates.csv"
    summary_yaml = output / "srim_file_index_summary.yaml"
    save_dataframe(df, index_csv)
    save_dataframe(df[df["import_candidate"].astype(bool)].copy() if not df.empty else df, candidates_csv)
    write_yaml(summary, summary_yaml)
    return {
        "srim_file_index_csv": str(index_csv.resolve()),
        "srim_import_candidates_csv": str(candidates_csv.resolve()),
        "srim_file_index_summary_yaml": str(summary_yaml.resolve()),
    }


def _infer_material_projectile_from_name(path: Path) -> dict[str, str | None]:
    text = path.stem.replace("-", "_")
    projectile = None
    material = None
    match = re.search(r"(Ar|CF\d?|F|O|N2?)_?on_?([A-Za-z0-9]+)", text, flags=re.IGNORECASE)
    if match:
        projectile = match.group(1)
        material = match.group(2)
    return {"projectile": projectile, "material": material}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Index local SRIM output/install folders and identify import candidates.")
    parser.add_argument("--paths-config", type=Path, default=DEFAULT_PATHS)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "physics_priors" / "srim_index")
    parser.add_argument("--print-candidates", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    outputs = write_srim_index_outputs(args.paths_config, args.output_dir)
    _, summary = scan_srim_paths(args.paths_config)
    print("SRIM data index complete:")
    print(f"  files: {summary['file_count']}")
    print(f"  import candidates: {summary['import_candidate_count']}")
    print(f"  recommendation: {summary['recommendation']}")
    for key, value in outputs.items():
        print(f"  {key}: {value}")

    if args.print_candidates:
        candidates = pd.read_csv(outputs["srim_import_candidates_csv"])
        if candidates.empty:
            print("No import candidates found.")
        else:
            print(candidates.to_string(index=False))


if __name__ == "__main__":
    main()
