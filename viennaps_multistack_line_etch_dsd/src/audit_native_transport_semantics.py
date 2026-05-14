from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import deep_merge_dicts, ensure_directory, load_yaml, save_dataframe, write_text, write_yaml
from native_flux_utils import flux_mesh_dataframe, mesh_data_inventory, write_flux_mesh_outputs
from run_native_oxide_only_proof import (
    _select_case_config,
    build_oxide_only_stack,
    build_process,
    viennaps_required,
)


AUDIT_FIELDS = ["ionSputterFlux", "ionEnhancedFlux", "ionpeFlux", "etchantFlux", "polyFlux"]


def _case_definitions() -> list[dict[str, Any]]:
    return [
        {"case_id": "baseline", "knob": "baseline", "value": 1.0, "overrides": {}},
        {"case_id": "ionFlux_low", "knob": "ionFlux", "value": 0.5, "overrides": {"process": {"ionFlux": 9.0}}},
        {"case_id": "ionFlux_high", "knob": "ionFlux", "value": 2.0, "overrides": {"process": {"ionFlux": 36.0}}},
        {"case_id": "etchantFlux_low", "knob": "etchantFlux", "value": 0.5, "overrides": {"process": {"etchantFlux": 24.0}}},
        {"case_id": "etchantFlux_high", "knob": "etchantFlux", "value": 2.0, "overrides": {"process": {"etchantFlux": 96.0}}},
        {"case_id": "polyFlux_low", "knob": "polyFlux", "value": 0.5, "overrides": {"process": {"passivationFlux": 1.4}}},
        {"case_id": "polyFlux_high", "knob": "polyFlux", "value": 2.0, "overrides": {"process": {"passivationFlux": 5.6}}},
        {"case_id": "rays_low", "knob": "raysPerPoint", "value": 0.25, "overrides": {"solver": {"rays_per_point": 100}}},
        {"case_id": "rays_high", "knob": "raysPerPoint", "value": 2.0, "overrides": {"solver": {"rays_per_point": 800}}},
        {"case_id": "reflections_zero", "knob": "maxReflections", "value": 0.0, "overrides": {"solver": {"max_reflections": 0}}},
        {"case_id": "reflections_four", "knob": "maxReflections", "value": 4.0, "overrides": {"solver": {"max_reflections": 4}}},
        {"case_id": "sigmaEnergy_low", "knob": "sigmaEnergy", "value": 0.5, "overrides": {"process": {"sigmaEnergy_eV": 5.0}}},
        {"case_id": "sigmaEnergy_high", "knob": "sigmaEnergy", "value": 2.0, "overrides": {"process": {"sigmaEnergy_eV": 20.0}}},
        {"case_id": "ionExponent_low", "knob": "ionExponent", "value": 0.3, "overrides": {"process": {"ionExponent": 30.0}}},
        {"case_id": "ionExponent_high", "knob": "ionExponent", "value": 3.0, "overrides": {"process": {"ionExponent": 300.0}}},
    ]


def _region_mean(summary_df: pd.DataFrame, region: str, field: str) -> float:
    match = summary_df.loc[(summary_df["region"] == region) & (summary_df["field"] == field)]
    if match.empty:
        return float("nan")
    return float(match["mean"].iloc[0])


def _aggregate_case(case_id: str, knob: str, value: float, samples_df: pd.DataFrame, summary_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for field in AUDIT_FIELDS:
        if field not in samples_df.columns:
            continue
        values = samples_df[field].dropna().astype(float)
        if values.empty:
            continue
        bottom_mean = _region_mean(summary_df, "near_bottom_field", field)
        sidewall_mean = _region_mean(summary_df, "sidewall_or_edge", field)
        open_field_mean = _region_mean(summary_df, "open_field_top", field)
        protected_mean = _region_mean(summary_df, "protected_line_top", field)
        rows.append(
            {
                "case_id": case_id,
                "knob": knob,
                "knob_value": float(value),
                "field": field,
                "sample_count": int(values.size),
                "sum_unweighted": float(values.sum()),
                "mean_all": float(values.mean()),
                "median_all": float(values.median()),
                "min_all": float(values.min()),
                "max_all": float(values.max()),
                "bottom_mean": bottom_mean,
                "sidewall_mean": sidewall_mean,
                "open_field_mean": open_field_mean,
                "protected_line_top_mean": protected_mean,
                "bottom_to_sidewall_ratio": bottom_mean / sidewall_mean if sidewall_mean and sidewall_mean == sidewall_mean else float("nan"),
                "open_field_to_protected_ratio": open_field_mean / protected_mean if protected_mean and protected_mean == protected_mean else float("nan"),
            }
        )
    return rows


def audit_native_transport_semantics(
    config_path: Path,
    semantics_path: Path,
    output_dir: Path,
    base_case_id: str | None,
) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)
    config = load_yaml(config_path)
    semantics = load_yaml(semantics_path)
    base_config, base_meta = _select_case_config(config, base_case_id)
    output_dir = ensure_directory(output_dir)
    cases_dir = ensure_directory(output_dir / "cases")

    aggregate_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    inventories: dict[str, Any] = {}

    for case_def in _case_definitions():
        case_id = str(case_def["case_id"])
        case_dir = ensure_directory(cases_dir / case_id)
        case_config = deep_merge_dicts(base_config, case_def["overrides"])
        domain, stack_summary = build_oxide_only_stack(case_config)
        process, process_model_name = build_process(domain, case_config)
        flux_mesh = process.calculateFlux()
        if flux_mesh is None:
            raise RuntimeError(f"process.calculateFlux() returned None for audit case {case_id}.")

        outputs = write_flux_mesh_outputs(
            module=module,
            mesh=flux_mesh,
            output_dir=case_dir,
            prefix=case_id,
            geometry_cfg=case_config["geometry"],
            stack_summary=stack_summary,
        )
        samples_df = flux_mesh_dataframe(flux_mesh, case_config["geometry"], stack_summary)
        summary_df = pd.read_csv(outputs["flux_summary_csv"])
        inventory = mesh_data_inventory(flux_mesh)
        inventories[case_id] = inventory

        aggregate_rows.extend(
            _aggregate_case(
                case_id=case_id,
                knob=str(case_def["knob"]),
                value=float(case_def["value"]),
                samples_df=samples_df,
                summary_df=summary_df,
            )
        )
        case_rows.append(
            {
                "case_id": case_id,
                "knob": str(case_def["knob"]),
                "knob_value": float(case_def["value"]),
                "process_model_name": process_model_name,
                "ionFlux": float(case_config["process"]["ionFlux"]),
                "etchantFlux": float(case_config["process"]["etchantFlux"]),
                "passivationFlux": float(case_config["process"]["passivationFlux"]),
                "meanEnergy_eV": float(case_config["process"]["meanEnergy_eV"]),
                "sigmaEnergy_eV": float(case_config["process"]["sigmaEnergy_eV"]),
                "ionExponent": float(case_config["process"]["ionExponent"]),
                "rays_per_point": int(case_config["solver"].get("rays_per_point", 0)),
                "max_reflections": int(case_config["solver"].get("max_reflections", -1)),
                "scalar_labels": ", ".join(inventory["scalar_labels"]),
                "vector_labels": ", ".join(inventory["vector_labels"]),
                **outputs,
            }
        )

    aggregate_df = pd.DataFrame(aggregate_rows)
    case_df = pd.DataFrame(case_rows)
    aggregate_csv = output_dir / "transport_semantics_audit.csv"
    cases_csv = output_dir / "transport_semantics_cases.csv"
    save_dataframe(aggregate_df, aggregate_csv)
    save_dataframe(case_df, cases_csv)

    baseline_df = aggregate_df.loc[aggregate_df["case_id"] == "baseline", ["field", "mean_all"]].rename(
        columns={"mean_all": "baseline_mean_all"}
    )
    response_df = aggregate_df.merge(baseline_df, on="field", how="left")
    response_df["mean_all_ratio_to_baseline"] = response_df["mean_all"] / response_df["baseline_mean_all"].replace(0.0, pd.NA)
    response_csv = output_dir / "transport_semantics_response_ratios.csv"
    save_dataframe(response_df, response_csv)

    observed_semantics = {
        "transport_semantics_version": semantics.get("transport_semantics_version", 0.1),
        "mode": "native_viennaps_transport_semantics_audit",
        "base_case_id": base_meta["case_id"],
        "process_model_name": "ps.d2.FluorocarbonEtching",
        "source": "Process.calculateFlux() on fresh native domains; no profile forcing",
        "input_semantics_file": str(semantics_path.resolve()),
        "observed_scalar_labels": sorted({label for inventory in inventories.values() for label in inventory["scalar_labels"]}),
        "observed_vector_labels": sorted({label for inventory in inventories.values() for label in inventory["vector_labels"]}),
        "audit_cases": case_rows,
        "outputs": {
            "transport_semantics_audit_csv": str(aggregate_csv.resolve()),
            "transport_semantics_cases_csv": str(cases_csv.resolve()),
            "transport_semantics_response_ratios_csv": str(response_csv.resolve()),
        },
        "warnings": [
            "sum_unweighted and mean_all are operational diagnostics, not verified physical units.",
            "One-knob flux response does not prove field semantics; it only audits observed native behavior.",
            "Do not use this audit to add ARDE or charging geometry forcing.",
        ],
    }
    write_yaml(observed_semantics, output_dir / "transport_semantics_observed.yaml")
    write_text(
        "\n".join(
            [
                "mode: native_viennaps_transport_semantics_audit",
                f"base_case_id: {base_meta['case_id']}",
                f"case_count: {len(case_rows)}",
                f"observed_scalar_labels: {observed_semantics['observed_scalar_labels']}",
                f"observed_vector_labels: {observed_semantics['observed_vector_labels']}",
                f"transport_semantics_audit_csv: {aggregate_csv.resolve()}",
                f"transport_semantics_response_ratios_csv: {response_csv.resolve()}",
            ]
        ),
        output_dir / "transport_semantics_audit_log.txt",
    )
    return observed_semantics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit native ViennaPS transport field semantics with one-knob flux probes.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "config" / "native_oxide_only_proof.yaml"),
        help="Native oxide-only proof config.",
    )
    parser.add_argument(
        "--semantics",
        type=str,
        default=str(ROOT / "config" / "transport_semantics.yaml"),
        help="Transport semantics metadata YAML.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "results" / "transport_audits" / "native_flux_semantics_baseline"),
        help="Output directory for audit products.",
    )
    parser.add_argument("--case-id", type=str, default="baseline", help="Base case ID from native oxide config.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    case_id = args.case_id.strip() if args.case_id is not None else None
    if case_id == "":
        case_id = None
    summary = audit_native_transport_semantics(
        config_path=Path(args.config),
        semantics_path=Path(args.semantics),
        output_dir=Path(args.output_dir),
        base_case_id=case_id,
    )
    print("Native transport semantics audit completed.")
    print(summary["outputs"]["transport_semantics_audit_csv"])


if __name__ == "__main__":
    main()
