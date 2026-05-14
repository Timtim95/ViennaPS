from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import deep_merge_dicts, ensure_directory, load_yaml, write_text, write_yaml
from native_flux_utils import write_flux_mesh_outputs
from run_native_oxide_only_proof import (
    _select_case_config,
    build_oxide_only_stack,
    build_process,
    viennaps_required,
)


def _override_process_duration(case_config: dict[str, Any], duration_s: float) -> dict[str, Any]:
    return deep_merge_dicts(case_config, {"process": {"duration_s": float(duration_s)}})


def _calculate_and_write_flux(
    domain: Any,
    case_config: dict[str, Any],
    stack_summary: dict[str, Any],
    output_dir: Path,
    prefix: str,
) -> dict[str, str]:
    module = viennaps_required()
    process, _ = build_process(domain, case_config)
    flux_mesh = process.calculateFlux()
    if flux_mesh is None:
        raise RuntimeError("ViennaPS process.calculateFlux() returned None.")
    return write_flux_mesh_outputs(
        module=module,
        mesh=flux_mesh,
        output_dir=output_dir,
        prefix=prefix,
        geometry_cfg=case_config["geometry"],
        stack_summary=stack_summary,
    )


def probe_native_flux_fields(
    config_path: Path,
    output_dir: Path,
    case_id: str | None = "baseline",
    apply_step_s: float = 0.0,
) -> dict[str, Any]:
    module = viennaps_required()
    module.Logger.setLogLevel(module.LogLevel.INFO)
    config = load_yaml(config_path)
    case_config, case_meta = _select_case_config(config, case_id)
    output_dir = ensure_directory(output_dir)

    domain, stack_summary = build_oxide_only_stack(case_config)
    pre_apply_outputs = _calculate_and_write_flux(
        domain=domain,
        case_config=case_config,
        stack_summary=stack_summary,
        output_dir=output_dir,
        prefix="pre_apply",
    )
    pre_apply_inventory = load_yaml(pre_apply_outputs["flux_inventory_yaml"])
    outputs: dict[str, Any] = {"pre_apply": pre_apply_outputs}

    if apply_step_s > 0.0:
        step_config = _override_process_duration(case_config, apply_step_s)
        process, process_model_name = build_process(domain, step_config)
        process.apply()
        post_surface = output_dir / "post_step_surface_interfaces.vtp"
        post_volume = output_dir / "post_step_volume"
        domain.saveSurfaceMesh(str(post_surface), True)
        domain.saveVolumeMesh(str(post_volume))
        outputs["post_step_geometry"] = {
            "surface_interfaces_vtp": str(post_surface.resolve()),
            "volume_vtu": str((output_dir / "post_step_volume_volume.vtu").resolve()),
            "process_model_name": process_model_name,
            "process_apply_called": True,
            "applied_step_s": float(apply_step_s),
        }
        outputs["post_step"] = _calculate_and_write_flux(
            domain=domain,
            case_config=case_config,
            stack_summary=stack_summary,
            output_dir=output_dir,
            prefix="post_step",
        )

    summary = {
        "case_id": case_meta["case_id"],
        "case_description": case_meta["description"],
        "mode": "native_viennaps_flux_probe",
        "source": "process.calculateFlux()",
        "process_model_name": "ps.d2.FluorocarbonEtching",
        "geometry": case_config["geometry"],
        "stack_summary": stack_summary,
        "process": case_config["process"],
        "solver": case_config["solver"],
        "pre_apply_flux_inventory": pre_apply_inventory,
        "outputs": outputs,
        "notes": [
            "This diagnostic reports native ViennaPS flux mesh fields. It does not derive fluxes from PNGs or fallback geometry.",
            "Use the *_flux_samples.csv files for spatial flux-vs-position analysis and the *_flux_summary.csv files for quick region statistics.",
        ],
    }
    write_yaml(summary, output_dir / "native_flux_probe_summary.yaml")
    write_text(
        "\n".join(
            [
                f"case_id: {summary['case_id']}",
                "mode: native_viennaps_flux_probe",
                "source: process.calculateFlux()",
                f"scalar_labels: {summary['pre_apply_flux_inventory']['scalar_labels']}",
                f"vector_labels: {summary['pre_apply_flux_inventory']['vector_labels']}",
                f"pre_apply_samples: {outputs['pre_apply']['flux_samples_csv']}",
                f"pre_apply_summary: {outputs['pre_apply']['flux_summary_csv']}",
            ]
        ),
        output_dir / "native_flux_probe_log.txt",
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Probe native ViennaPS flux fields from process.calculateFlux().")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "config" / "native_oxide_only_proof.yaml"),
        help="Native oxide-only config path.",
    )
    parser.add_argument("--case-id", type=str, default="baseline", help="Sensitivity case ID.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "runs" / "native_flux_probe" / "baseline"),
        help="Output directory for flux VTP/CSV/YAML diagnostics.",
    )
    parser.add_argument(
        "--apply-step-s",
        type=float,
        default=0.0,
        help="If >0, apply this native process step and probe flux again after evolution.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    case_id = args.case_id.strip() if args.case_id is not None else None
    if case_id == "":
        case_id = None
    summary = probe_native_flux_fields(
        config_path=Path(args.config),
        output_dir=Path(args.output_dir),
        case_id=case_id,
        apply_step_s=float(args.apply_step_s),
    )
    print(f"Native flux probe completed: {summary['case_id']}")
    print(f"Summary: {Path(args.output_dir).resolve() / 'native_flux_probe_summary.yaml'}")


if __name__ == "__main__":
    main()
