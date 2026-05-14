from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import ensure_directory, load_yaml, save_dataframe, write_json, write_yaml
from sputter_yield import REQUIRED_COLUMNS, load_srim_yield_table, summarize_srim_table, validate_srim_yield_table


DEFAULT_TARGETS = ROOT / "config" / "srim_trim_targets.yaml"
ELEMENTS = {
    "H": {"z": 1, "mass_amu": 1.008},
    "C": {"z": 6, "mass_amu": 12.011},
    "N": {"z": 7, "mass_amu": 14.007},
    "O": {"z": 8, "mass_amu": 15.999},
    "F": {"z": 9, "mass_amu": 18.998},
    "Ar": {"z": 18, "mass_amu": 39.948},
    "Si": {"z": 14, "mass_amu": 28.085},
    "Al": {"z": 13, "mass_amu": 26.982},
    "Ti": {"z": 22, "mass_amu": 47.867},
    "W": {"z": 74, "mass_amu": 183.84},
}


def _composition_text(composition: dict[str, Any]) -> str:
    return ";".join(f"{element}:{float(amount):g}" for element, amount in sorted(composition.items()))


def build_trim_run_matrix(targets_config: dict[str, Any]) -> pd.DataFrame:
    projectile = targets_config.get("projectile", {})
    projectile_name = str(projectile.get("name", "Ar+"))
    energies = [float(value) for value in targets_config.get("energy_grid_eV", [])]
    angles = [float(value) for value in targets_config.get("angle_grid_deg", [])]
    rows: list[dict[str, Any]] = []
    for target in targets_config.get("targets", []):
        for energy_eV in energies:
            for angle_deg in angles:
                rows.append(
                    {
                        "target_id": str(target["target_id"]),
                        "material": str(target["material"]),
                        "projectile": projectile_name,
                        "energy_eV": float(energy_eV),
                        "incidence_angle_deg": float(angle_deg),
                        "density_g_cm3": float(target.get("density_g_cm3", float("nan"))),
                        "composition": _composition_text(target.get("composition", {})),
                        "role": str(target.get("role", "")),
                        "confidence": str(target.get("confidence", "")),
                        "requested_output_schema": "material,projectile,energy_eV,incidence_angle_deg,sputter_yield_atoms_per_ion",
                    }
                )
    return pd.DataFrame(rows)


def write_trim_requests(targets_path: Path | str, output_dir: Path | str) -> dict[str, str]:
    config = load_yaml(targets_path)
    output = ensure_directory(output_dir)
    matrix = build_trim_run_matrix(config)
    matrix_csv = output / "trim_run_matrix.csv"
    save_dataframe(matrix, matrix_csv)

    request_dir = ensure_directory(output / "trim_requests")
    for target in config.get("targets", []):
        target_id = str(target["target_id"])
        target_rows = matrix[matrix["target_id"].astype(str) == target_id]
        save_dataframe(target_rows, request_dir / f"{target_id}_run_matrix.csv")
        write_json(
            {
                "target": target,
                "projectile": config.get("projectile", {}),
                "energy_grid_eV": config.get("energy_grid_eV", []),
                "angle_grid_deg": config.get("angle_grid_deg", []),
                "output_schema": sorted(REQUIRED_COLUMNS),
                "guardrail": "Request file only. Populate sputter_yield_atoms_per_ion from generated SRIM/TRIM output.",
            },
            request_dir / f"{target_id}_request.json",
        )

    manifest = {
        "mode": "srim_trim_request_matrix",
        "targets_config": str(Path(targets_path).resolve()),
        "srim_install_root": config.get("srim", {}).get("install_root", ""),
        "srim_output_root": config.get("srim", {}).get("output_root", ""),
        "run_count": int(len(matrix)),
        "target_count": int(len(config.get("targets", []))),
        "outputs": {
            "trim_run_matrix_csv": str(matrix_csv.resolve()),
            "trim_requests_dir": str(request_dir.resolve()),
        },
        "notes": [
            "This does not run the SRIM GUI or create fake sputter yields.",
            "After SRIM/TRIM runs are completed, import canonical CSVs with --import-dir.",
        ],
    }
    manifest_yaml = output / "srim_trim_request_manifest.yaml"
    write_yaml(manifest, manifest_yaml)
    return {
        "trim_run_matrix_csv": str(matrix_csv.resolve()),
        "trim_requests_dir": str(request_dir.resolve()),
        "manifest_yaml": str(manifest_yaml.resolve()),
    }


def _stoich_vector(composition: dict[str, Any], elements: list[str]) -> list[float]:
    total = sum(max(0.0, float(composition[element])) for element in elements)
    if total <= 0.0:
        return [0.0 for _ in elements]
    return [float(composition[element]) / total for element in elements]


def render_trim_in(
    *,
    target: dict[str, Any],
    projectile: dict[str, Any],
    energy_eV: float,
    angle_deg: float,
    ion_count: int,
    layer_width_angstrom: float,
) -> str:
    projectile_element = str(projectile.get("element", "Ar"))
    if projectile_element not in ELEMENTS:
        raise ValueError(f"Missing projectile element metadata for `{projectile_element}`.")
    composition = dict(target.get("composition", {}))
    elements = [element for element in composition if element in ELEMENTS]
    if not elements:
        raise ValueError(f"Target `{target.get('target_id')}` has no supported elements in its composition.")
    stoich = _stoich_vector(composition, elements)
    projectile_meta = ELEMENTS[projectile_element]
    title = f"{projectile_element} into {target['material']} {target['target_id']}"[:38]
    energy_keV = float(energy_eV) / 1000.0
    target_name = str(target.get("display_name", target["material"]))[:24]
    density = float(target.get("density_g_cm3", 1.0))

    element_lines = []
    for index, element in enumerate(elements, start=1):
        meta = ELEMENTS[element]
        element_lines.append(f"Atom {index} = {element:<2}= {int(meta['z']):9d}{float(meta['mass_amu']):8.3f}")

    layer_header = "Layer   Layer Name /               Width Density" + "".join(
        f"{element}({int(ELEMENTS[element]['z'])})".rjust(9) for element in elements
    )
    layer_subheader = "Numb.   Description                (Ang) (g/cm3)" + "".join("Stoich".rjust(9) for _ in elements)
    stoich_text = "".join(f"{value:9.6f}" for value in stoich)
    zeros = " ".join("0" for _ in elements)
    ones = " ".join("1" for _ in elements)
    displacement = " ".join("25" for _ in elements)
    lattice_binding = " ".join("3.0" for _ in elements)
    surface_binding = " ".join("4.0" for _ in elements)

    return "\n".join(
        [
            "==> SRIM-2008.04 This file controls TRIM Calculations.",
            "Ion: Z1 ,  M1,  Energy (keV), Angle,Number,Bragg Corr,AutoSave Number.",
            f"{int(projectile_meta['z']):6d}{float(projectile_meta['mass_amu']):9.3f}{energy_keV:12.6f}{float(angle_deg):8.3f}{int(ion_count):8d}{0:9d}{max(1000, int(ion_count // 10)):9d}",
            "Cascades(1=No;2=Full;3=Sputt;4-5=Ions;6-7=Neutrons), Random Number Seed, Reminders",
            f"{3:23d}{0:36d}{0:8d}",
            "Diskfiles (0=no,1=yes): Ranges, Backscatt, Transmit, Sputtered, Collisions(1=Ion;2=Ion+Recoils), Special EXYZ.txt file",
            f"{0:27d}{0:8d}{0:12d}{1:8d}{0:16d}{0:32d}",
            "Target material : Number of Elements & Layers",
            f"\"{title:<38}\"{len(elements):8d}{1:16d}",
            "PlotType (0-5); Plot Depths: Xmin, Xmax(Ang.) [=0 0 for Viewing Full Target]",
            f"{5:8d}{0:26d}{int(layer_width_angstrom):16d}",
            "Target Elements:    Z   Mass(amu)",
            *element_lines,
            layer_header,
            layer_subheader,
            f"{1:2d}      \"{target_name:<24}\"{int(layer_width_angstrom):6d}{density:7.3f}{stoich_text}",
            "0  Target layer phases (0=Solid, 1=Gas)",
            f"{zeros} ",
            "Target Compound Corrections (Bragg)",
            f"{ones}  ",
            "Individual target atom displacement energies (eV)",
            f" {displacement}",
            "Individual target atom lattice binding energies (eV)",
            f" {lattice_binding}",
            "Individual target atom surface binding energies (eV)",
            f" {surface_binding}",
            "Stopping Power Version (1=2008, 0=2008)",
            " 0 ",
            "",
        ]
    )


def write_trim_input_decks(
    targets_path: Path | str,
    output_dir: Path | str,
    *,
    ion_count: int = 5000,
    layer_width_angstrom: float = 1000.0,
) -> dict[str, str]:
    config = load_yaml(targets_path)
    output = ensure_directory(output_dir)
    decks_dir = ensure_directory(output / "trim_in_decks")
    matrix = build_trim_run_matrix(config)
    deck_rows: list[dict[str, Any]] = []
    targets_by_id = {str(target["target_id"]): target for target in config.get("targets", [])}
    for row in matrix.itertuples(index=False):
        target_id = str(getattr(row, "target_id"))
        target = targets_by_id[target_id]
        deck_name = f"{target_id}_E{int(round(float(getattr(row, 'energy_eV'))))}_A{int(round(float(getattr(row, 'incidence_angle_deg'))))}_TRIM.IN"
        deck_path = decks_dir / deck_name
        deck_path.write_text(
            render_trim_in(
                target=target,
                projectile=config.get("projectile", {}),
                energy_eV=float(getattr(row, "energy_eV")),
                angle_deg=float(getattr(row, "incidence_angle_deg")),
                ion_count=int(ion_count),
                layer_width_angstrom=float(layer_width_angstrom),
            ),
            encoding="utf-8",
        )
        deck_rows.append(
            {
                "target_id": target_id,
                "material": str(getattr(row, "material")),
                "projectile": str(getattr(row, "projectile")),
                "energy_eV": float(getattr(row, "energy_eV")),
                "incidence_angle_deg": float(getattr(row, "incidence_angle_deg")),
                "trim_in_path": str(deck_path.resolve()),
                "ion_count": int(ion_count),
                "layer_width_angstrom": float(layer_width_angstrom),
            }
        )
    deck_index_csv = output / "trim_input_deck_index.csv"
    save_dataframe(pd.DataFrame(deck_rows), deck_index_csv)
    return {
        "trim_input_decks_dir": str(decks_dir.resolve()),
        "trim_input_deck_index_csv": str(deck_index_csv.resolve()),
    }


def _canonical_csv_files(import_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in import_dir.rglob("*.csv"):
        try:
            columns = set(pd.read_csv(path, nrows=1).columns)
        except Exception:
            continue
        if REQUIRED_COLUMNS.issubset(columns):
            files.append(path)
    return sorted(files)


def import_srim_yield_csvs(import_dir: Path | str, output_csv: Path | str) -> dict[str, str]:
    import_root = Path(import_dir)
    output_path = Path(output_csv)
    ensure_directory(output_path.parent)
    files = _canonical_csv_files(import_root) if import_root.exists() else []
    frames: list[pd.DataFrame] = []
    for file in files:
        df = load_srim_yield_table(file)
        if not df.empty:
            df.insert(0, "source_file", str(file.resolve()))
            frames.append(df)
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["source_file", *sorted(REQUIRED_COLUMNS)])
    save_dataframe(combined, output_path)

    summary_df = summarize_srim_table(combined.drop(columns=["source_file"], errors="ignore"))
    summary_csv = output_path.with_name(output_path.stem + "_summary.csv")
    issues = validate_srim_yield_table(combined.drop(columns=["source_file"], errors="ignore"))
    issues_csv = output_path.with_name(output_path.stem + "_validation_issues.csv")
    save_dataframe(summary_df, summary_csv)
    save_dataframe(pd.DataFrame(issues), issues_csv)
    manifest = {
        "mode": "srim_sputter_yield_import",
        "import_dir": str(import_root.resolve()) if import_root.exists() else str(import_root),
        "source_file_count": int(len(files)),
        "row_count": int(len(combined)),
        "outputs": {
            "combined_srim_yield_csv": str(output_path.resolve()),
            "summary_csv": str(summary_csv.resolve()),
            "validation_issues_csv": str(issues_csv.resolve()),
        },
        "guardrails": [
            "Only canonical CSV files with required sputter-yield columns are imported.",
            "SRIM output parsing is intentionally conservative until actual generated files are inspected.",
        ],
    }
    manifest_yaml = output_path.with_name(output_path.stem + "_manifest.yaml")
    write_yaml(manifest, manifest_yaml)
    return {
        "combined_srim_yield_csv": str(output_path.resolve()),
        "summary_csv": str(summary_csv.resolve()),
        "validation_issues_csv": str(issues_csv.resolve()),
        "manifest_yaml": str(manifest_yaml.resolve()),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and import SRIM/TRIM sputter-yield priors.")
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "physics_priors" / "srim_trim_requests")
    parser.add_argument("--write-run-matrix", action="store_true")
    parser.add_argument("--write-trim-inputs", action="store_true", help="Write per-case TRIM.IN deck templates; does not launch TRIM.")
    parser.add_argument("--ion-count", type=int, default=5000)
    parser.add_argument("--layer-width-angstrom", type=float, default=1000.0)
    parser.add_argument("--import-dir", type=Path, default=None, help="Directory containing canonical generated SRIM yield CSVs.")
    parser.add_argument("--combined-output", type=Path, default=ROOT / "data" / "srim" / "generated" / "srim_yields_combined.csv")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.write_run_matrix or args.import_dir is None:
        outputs = write_trim_requests(args.targets, args.output_dir)
        print("SRIM/TRIM request matrix written:")
        for key, value in outputs.items():
            print(f"  {key}: {value}")
    if args.write_trim_inputs:
        outputs = write_trim_input_decks(
            args.targets,
            args.output_dir,
            ion_count=int(args.ion_count),
            layer_width_angstrom=float(args.layer_width_angstrom),
        )
        print("TRIM.IN deck templates written:")
        for key, value in outputs.items():
            print(f"  {key}: {value}")
    if args.import_dir is not None:
        outputs = import_srim_yield_csvs(args.import_dir, args.combined_output)
        print("SRIM/TRIM canonical yield import complete:")
        for key, value in outputs.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
