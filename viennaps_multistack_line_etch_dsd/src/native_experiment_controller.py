from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from io_utils import ensure_directory, load_yaml, save_dataframe, write_yaml


HEAVY_NATIVE_MARKERS = [
    "run_native_dsd_pcm_sweep.py",
    "run_native_pcm_endpoint_case.py",
    "run_native_pcm_3d_ler_case.py",
]
RECIPE_COLUMNS = ["N2", "CHF3_CF4_ratio", "RF_power", "pressure_mTorr", "Ar", "bias"]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def local_campaign_id() -> str:
    return "native_dsd_pcm_" + datetime.now().strftime("%Y%m%d_%H%M%S")


def _run_powershell_json(command: str) -> Any:
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        cwd=str(ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    text = completed.stdout.strip()
    if not text:
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return []


def list_python_processes() -> list[dict[str, Any]]:
    command = (
        "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
        "Select-Object ProcessId,CommandLine,CreationDate | ConvertTo-Json -Depth 3"
    )
    data = _run_powershell_json(command)
    if isinstance(data, dict):
        data = [data]
    processes: list[dict[str, Any]] = []
    for item in data or []:
        process_id = int(item.get("ProcessId", 0))
        cpu = 0.0
        cpu_data = _run_powershell_json(
            f"Get-Process -Id {process_id} -ErrorAction SilentlyContinue | "
            "Select-Object Id,CPU,StartTime | ConvertTo-Json -Depth 3"
        )
        if isinstance(cpu_data, dict):
            cpu = float(cpu_data.get("CPU") or 0.0)
        processes.append(
            {
                "pid": process_id,
                "command_line": str(item.get("CommandLine", "")),
                "creation_date": str(item.get("CreationDate", "")),
                "cpu_seconds": cpu,
            }
        )
    return processes


def active_heavy_native_jobs() -> list[dict[str, Any]]:
    this_pid = os.getpid()
    jobs = []
    for proc in list_python_processes():
        if int(proc["pid"]) == this_pid:
            continue
        command_line = str(proc.get("command_line", ""))
        if "native_experiment_controller.py" in command_line:
            continue
        if any(marker in command_line for marker in HEAVY_NATIVE_MARKERS):
            jobs.append(proc)
    return jobs


def newest_mtime(paths: list[Path]) -> float:
    newest = 0.0
    for path in paths:
        if not path.exists():
            continue
        if path.is_file():
            newest = max(newest, path.stat().st_mtime)
            continue
        for child in path.rglob("*"):
            try:
                if child.is_file():
                    newest = max(newest, child.stat().st_mtime)
            except OSError:
                continue
    return newest


def detect_stall(campaign_dir: Path, stall_minutes: float) -> bool:
    state_path = campaign_dir / "controller_state.csv"
    if not state_path.exists():
        return False
    state = pd.read_csv(state_path)
    if len(state) < 2:
        return False
    active = state[state["active_heavy_job_count"].astype(int) > 0].copy()
    if len(active) < 2:
        return False
    first = active.iloc[0]
    last = active.iloc[-1]
    first_time = pd.to_datetime(first["timestamp"], errors="coerce")
    last_time = pd.to_datetime(last["timestamp"], errors="coerce")
    if pd.isna(first_time) or pd.isna(last_time):
        return False
    elapsed_minutes = (last_time - first_time).total_seconds() / 60.0
    if elapsed_minutes < float(stall_minutes):
        return False
    artifact_static = float(last.get("newest_artifact_epoch", 0.0)) <= float(first.get("newest_artifact_epoch", 0.0)) + 1.0
    cpu_static = float(last.get("active_cpu_seconds", 0.0)) <= float(first.get("active_cpu_seconds", 0.0)) + 5.0
    summary_static = int(last.get("summary_rows", 0)) <= int(first.get("summary_rows", 0))
    return bool(artifact_static and cpu_static and summary_static)


def read_best_summary(results_dir: Path) -> tuple[pd.DataFrame, str]:
    final_csv = results_dir / "native_dsd_summary.csv"
    partial_csv = results_dir / "native_dsd_summary_partial.csv"
    if final_csv.exists():
        return pd.read_csv(final_csv), str(final_csv.resolve())
    if partial_csv.exists():
        return pd.read_csv(partial_csv), str(partial_csv.resolve())
    return pd.DataFrame(), ""


def read_failures(results_dir: Path) -> pd.DataFrame:
    failures_csv = results_dir / "native_dsd_failures.csv"
    if failures_csv.exists():
        return pd.read_csv(failures_csv)
    return pd.DataFrame(columns=["run_id", "error", "run_dir"])


def classify_summary(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return summary
    classified = summary.copy()
    clear = pd.to_numeric(classified.get("final_oxide_clear_pct_max_window"), errors="coerce").fillna(0.0)
    recess = pd.to_numeric(classified.get("final_silicon_recess_max_nm"), errors="coerce").fillna(0.0)
    rate = pd.to_numeric(classified.get("oxide_etch_rate_A_per_s_mean_window"), errors="coerce").fillna(0.0)
    classes = []
    for clear_pct, silicon_recess, etch_rate in zip(clear, recess, rate):
        if clear_pct >= 95.0 and silicon_recess <= 20.0 and 5.0 <= etch_rate <= 25.0:
            classes.append("good_landing")
        elif silicon_recess > 20.0:
            classes.append("over_aggressive")
        elif clear_pct < 50.0:
            classes.append("under_etched")
        elif clear_pct < 95.0 and silicon_recess <= 10.0 and 3.0 <= etch_rate <= 8.0:
            classes.append("promising_slow")
        else:
            classes.append("transport_outlier")
    classified["experiment_class"] = classes
    safe_score = clear - 2.0 * recess
    classified["selection_score"] = safe_score
    return classified


def choose_followups(classified: pd.DataFrame, max_followups: int, allow_3d_tier0: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if classified.empty:
        return pd.DataFrame(rows)

    def add_candidate(kind: str, source: pd.Series, reason: str, rays: int, max_time_s: float, priority: int) -> None:
        if len(rows) >= max_followups:
            return
        rows.append(
            {
                "followup_id": f"{priority:02d}_{kind}_{source['run_id']}",
                "followup_type": kind,
                "source_run_id": str(source["run_id"]),
                "selection_reason": reason,
                "rays_per_point": int(rays),
                "max_time_s": float(max_time_s),
                "max_reflections": 1,
                "chunk_time_s": 12.0,
                "status": "selected",
                "priority": int(priority),
            }
        )

    center = classified[classified["run_id"].astype(str) == "run_001"]
    if not center.empty:
        add_candidate("center_high_ray", center.iloc[0], "center recipe confirmation", 120, 170.0, 10)

    good = classified[classified["experiment_class"] == "good_landing"].copy()
    if not good.empty:
        good = good.sort_values(["selection_score", "final_silicon_recess_max_nm"], ascending=[False, True])
        best = good.iloc[0]
        if not any(row["source_run_id"] == str(best["run_id"]) for row in rows):
            add_candidate("best_safe_high_ray", best, "highest safe landing score", 120, 170.0, 20)

        fastest = good.sort_values(["oxide_etch_rate_A_per_s_mean_window", "final_silicon_recess_max_nm"], ascending=[False, True]).iloc[0]
        if not any(row["source_run_id"] == str(fastest["run_id"]) for row in rows):
            add_candidate("fastest_safe_high_ray", fastest, "fastest safe landing candidate", 120, 170.0, 30)

    slow = classified[classified["experiment_class"].isin(["under_etched", "promising_slow"])].copy()
    if not slow.empty:
        slow = slow.sort_values(["oxide_etch_rate_A_per_s_mean_window", "final_silicon_recess_max_nm"], ascending=[False, True])
        candidate = slow.iloc[0]
        if not any(row["source_run_id"] == str(candidate["run_id"]) for row in rows):
            add_candidate("extended_slow", candidate, "best low-gouge incomplete-clear candidate", 80, 260.0, 40)

    if allow_3d_tier0 and len(rows) < max_followups:
        rows.append(
            {
                "followup_id": "90_smooth_d3_tier0",
                "followup_type": "smooth_d3_tier0",
                "source_run_id": "low_energy",
                "selection_reason": "small true d3 smooth-line runtime characterization",
                "rays_per_point": 10,
                "max_time_s": 6.0,
                "max_reflections": 1,
                "chunk_time_s": 6.0,
                "status": "selected",
                "priority": 90,
            }
        )

    return pd.DataFrame(rows).sort_values("priority") if rows else pd.DataFrame(rows)


def command_for_followup(row: pd.Series, campaign_dir: Path, design_path: Path) -> tuple[list[str], Path, Path, Path | None]:
    followup_id = str(row["followup_id"])
    followup_type = str(row["followup_type"])
    run_root = ROOT / "runs" / "native_experiments" / campaign_dir.name / followup_id
    result_root = campaign_dir / "followups" / followup_id
    ensure_directory(run_root)
    ensure_directory(result_root)

    if followup_type == "smooth_d3_tier0":
        command = [
            sys.executable,
            "src\\run_native_pcm_3d_ler_case.py",
            "--case-id",
            "low_energy",
            "--output-dir",
            str(run_root),
            "--line-width-nm",
            "80",
            "--length-nm",
            "300",
            "--domain-width-nm",
            "400",
            "--grid-delta-nm",
            "8",
            "--edge-rms-nm",
            "0",
            "--chunk-time-s",
            str(float(row["chunk_time_s"])),
            "--max-time-s",
            str(float(row["max_time_s"])),
            "--rays-per-point",
            str(int(row["rays_per_point"])),
            "--max-reflections",
            str(int(row["max_reflections"])),
            "--save-volume",
            "false",
            "--no-final-flux",
        ]
        return command, result_root, run_root, None

    design = pd.read_csv(design_path)
    source_num = int(str(row["source_run_id"]).replace("run_", ""))
    selected = design[design["run_id"].astype(int) == source_num]
    if selected.empty:
        raise ValueError(f"Could not find source run {row['source_run_id']} in design {design_path}")
    mini_design = result_root / "followup_design.csv"
    save_dataframe(selected, mini_design)
    command = [
        sys.executable,
        "src\\run_native_dsd_pcm_sweep.py",
        "--design",
        str(mini_design),
        "--output-root",
        str(run_root),
        "--results",
        str(result_root),
        "--rays-per-point",
        str(int(row["rays_per_point"])),
        "--max-reflections",
        str(int(row["max_reflections"])),
        "--chunk-time-s",
        str(float(row["chunk_time_s"])),
        "--max-time-s",
        str(float(row["max_time_s"])),
        "--overetch-fraction",
        "0.15",
        "--resume",
    ]
    return command, result_root, run_root, mini_design


def append_row(path: Path, row: dict[str, Any]) -> None:
    if path.exists():
        df = pd.read_csv(path)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    save_dataframe(df, path)


def write_standard_outputs(
    *,
    campaign_dir: Path,
    queue: pd.DataFrame,
    events: list[dict[str, Any]],
    summary: pd.DataFrame,
    failures: pd.DataFrame,
    selected: pd.DataFrame,
) -> None:
    save_dataframe(queue, campaign_dir / "experiment_queue.csv")
    save_dataframe(pd.DataFrame(events), campaign_dir / "experiment_events.csv")
    save_dataframe(summary, campaign_dir / "summary_metrics.csv")
    save_dataframe(failures, campaign_dir / "failures.csv")
    save_dataframe(selected, campaign_dir / "selected_followups.csv")


def launch_and_wait(command: list[str], result_root: Path, poll_seconds: int) -> tuple[int, int | None]:
    stdout = result_root / "stdout.log"
    stderr = result_root / "stderr.log"
    with stdout.open("w", encoding="utf-8") as out, stderr.open("w", encoding="utf-8") as err:
        proc = subprocess.Popen(command, cwd=str(ROOT), stdout=out, stderr=err)
        while proc.poll() is None:
            time.sleep(float(poll_seconds))
        return int(proc.returncode or 0), int(proc.pid)


def controller_once(args: argparse.Namespace, campaign_dir: Path, events: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    summary, summary_source = read_best_summary(args.watch_results)
    classified = classify_summary(summary)
    failures = read_failures(args.watch_results)
    selected = choose_followups(classified, int(args.max_followups), bool(args.allow_3d_tier0))
    heavy_jobs = active_heavy_native_jobs()
    newest = newest_mtime([args.watch_results, args.watch_runs])
    active_cpu_seconds = sum(float(job.get("cpu_seconds", 0.0)) for job in heavy_jobs)
    state = {
        "timestamp": utc_now_iso(),
        "active_heavy_job_count": len(heavy_jobs),
        "active_pids": ";".join(str(job["pid"]) for job in heavy_jobs),
        "active_cpu_seconds": float(active_cpu_seconds),
        "summary_rows": int(len(classified)),
        "summary_source": summary_source,
        "newest_artifact_epoch": float(newest),
        "newest_artifact_time": datetime.fromtimestamp(newest).isoformat(timespec="seconds") if newest else "",
        "stderr_bytes": int((args.watch_results / "native_dsd_sweep_stderr.log").stat().st_size)
        if (args.watch_results / "native_dsd_sweep_stderr.log").exists()
        else 0,
    }
    append_row(campaign_dir / "controller_state.csv", state)
    events.append({"timestamp": utc_now_iso(), "event_type": "poll", **state})
    queue = pd.DataFrame(
        [
            {
                "job_id": "watch_active_dsd",
                "job_type": "screening_dsd",
                "status": "running" if heavy_jobs else "complete_or_idle",
                "pid": state["active_pids"],
                "command": "external active DSD sweep",
                "output_root": str(args.watch_runs.resolve()),
                "results_root": str(args.watch_results.resolve()),
                "start_time": "",
                "end_time": "",
                "return_code": "",
            }
        ]
    )
    return queue, classified, failures, selected, state["active_pids"]


def run_controller(args: argparse.Namespace) -> dict[str, Path]:
    campaign_id = args.campaign_id or local_campaign_id()
    campaign_dir = ensure_directory(args.campaign_root / campaign_id)
    ensure_directory(campaign_dir / "followups")
    manifest = {
        "campaign_id": campaign_id,
        "mode": "native_experiment_controller",
        "created_at": utc_now_iso(),
        "watch_results": str(args.watch_results.resolve()),
        "watch_runs": str(args.watch_runs.resolve()),
        "design": str(args.design.resolve()),
        "standard_outputs": [
            "experiment_manifest.yaml",
            "experiment_queue.csv",
            "experiment_events.csv",
            "summary_metrics.csv",
            "failures.csv",
            "selected_followups.csv",
        ],
        "guardrails": [
            "one heavy native ViennaPS process at a time",
            "no fallback emulator work",
            "no seeded roughness unless explicitly selected",
            "recipe mapping is calibration-prior only",
        ],
    }
    write_yaml(manifest, campaign_dir / "experiment_manifest.yaml")

    events: list[dict[str, Any]] = []
    followup_queue = pd.DataFrame()

    while True:
        queue, summary, failures, selected, active_pids = controller_once(args, campaign_dir, events)
        write_standard_outputs(
            campaign_dir=campaign_dir,
            queue=pd.concat([queue, followup_queue], ignore_index=True) if not followup_queue.empty else queue,
            events=events,
            summary=summary,
            failures=failures,
            selected=selected,
        )
        if args.dry_run or args.once:
            events.append({"timestamp": utc_now_iso(), "event_type": "stop", "reason": "dry_run_or_once"})
            write_standard_outputs(
                campaign_dir=campaign_dir,
                queue=pd.concat([queue, followup_queue], ignore_index=True) if not followup_queue.empty else queue,
                events=events,
                summary=summary,
                failures=failures,
                selected=selected,
            )
            return {"campaign_dir": campaign_dir}

        stderr_path = args.watch_results / "native_dsd_sweep_stderr.log"
        if stderr_path.exists() and stderr_path.stat().st_size > 0:
            events.append({"timestamp": utc_now_iso(), "event_type": "stop", "reason": "stderr_detected", "path": str(stderr_path.resolve())})
            break

        if active_pids:
            if detect_stall(campaign_dir, float(args.stall_minutes)):
                events.append(
                    {
                        "timestamp": utc_now_iso(),
                        "event_type": "stop",
                        "reason": "stall_detected",
                        "stall_minutes": float(args.stall_minutes),
                    }
                )
                break
            time.sleep(float(args.poll_seconds))
            continue

        if selected.empty:
            events.append({"timestamp": utc_now_iso(), "event_type": "stop", "reason": "no_followups_selected"})
            break

        launched_count = 0
        followup_rows: list[dict[str, Any]] = []
        for _, selected_row in selected.iterrows():
            if launched_count >= int(args.max_followups):
                break
            command, result_root, run_root, mini_design = command_for_followup(selected_row, campaign_dir, args.design)
            job_id = str(selected_row["followup_id"])
            queue_row = {
                "job_id": job_id,
                "job_type": str(selected_row["followup_type"]),
                "status": "running",
                "pid": "",
                "command": " ".join(command),
                "output_root": str(run_root.resolve()),
                "results_root": str(result_root.resolve()),
                "start_time": utc_now_iso(),
                "end_time": "",
                "return_code": "",
                "design": str(mini_design.resolve()) if mini_design is not None else "",
            }
            followup_rows.append(queue_row)
            followup_queue = pd.DataFrame(followup_rows)
            write_standard_outputs(campaign_dir=campaign_dir, queue=pd.concat([queue, followup_queue], ignore_index=True), events=events, summary=summary, failures=failures, selected=selected)
            events.append({"timestamp": utc_now_iso(), "event_type": "launch_followup", "job_id": job_id, "command": queue_row["command"]})
            return_code, pid = launch_and_wait(command, result_root, int(args.poll_seconds))
            queue_row["pid"] = pid
            queue_row["status"] = "complete" if return_code == 0 else "failed"
            queue_row["end_time"] = utc_now_iso()
            queue_row["return_code"] = return_code
            followup_rows[-1] = queue_row
            followup_queue = pd.DataFrame(followup_rows)
            events.append({"timestamp": utc_now_iso(), "event_type": "followup_complete", "job_id": job_id, "return_code": return_code})
            write_standard_outputs(campaign_dir=campaign_dir, queue=pd.concat([queue, followup_queue], ignore_index=True), events=events, summary=summary, failures=failures, selected=selected)
            launched_count += 1
            if return_code != 0:
                break
        break

    queue, summary, failures, selected, _ = controller_once(args, campaign_dir, events)
    write_standard_outputs(
        campaign_dir=campaign_dir,
        queue=pd.concat([queue, followup_queue], ignore_index=True) if not followup_queue.empty else queue,
        events=events,
        summary=summary,
        failures=failures,
        selected=selected,
    )
    return {"campaign_dir": campaign_dir}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monitor native ViennaPS experiment campaigns and launch metric-selected followups.")
    parser.add_argument("--campaign-id", type=str, default="")
    parser.add_argument("--campaign-root", type=Path, default=ROOT / "results" / "native_experiments")
    parser.add_argument("--watch-results", type=Path, default=ROOT / "results" / "native_dsd_pcm_20ray")
    parser.add_argument("--watch-runs", type=Path, default=ROOT / "runs" / "native_dsd_pcm_20ray")
    parser.add_argument("--design", type=Path, default=ROOT / "designs" / "dsd_17_runs.csv")
    parser.add_argument("--poll-seconds", type=int, default=600)
    parser.add_argument("--max-followups", type=int, default=4)
    parser.add_argument("--stall-minutes", type=float, default=45.0)
    parser.add_argument("--allow-3d-tier0", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--once", action="store_true")
    return parser


def main() -> None:
    outputs = run_controller(build_arg_parser().parse_args())
    print(f"Native experiment campaign: {outputs['campaign_dir']}")


if __name__ == "__main__":
    main()
