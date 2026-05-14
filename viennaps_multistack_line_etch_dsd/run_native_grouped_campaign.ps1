param(
  [int]$WaitForPid = 0,
  [string]$CampaignId = "",
  [double]$SiliconBufferNm = 10.0,
  [int]$NumThreads = 8,
  [string]$FluxEngine = "AUTO"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if ([string]::IsNullOrWhiteSpace($CampaignId)) {
  $CampaignId = "six_hour_100A_" + (Get-Date -Format "yyyyMMdd_HHmmss")
}

$RunRoot = Join-Path $Root ("runs\native_campaigns\" + $CampaignId)
$ResultRoot = Join-Path $Root ("results\native_campaigns\" + $CampaignId)
$LogRoot = Join-Path $ResultRoot "logs"
New-Item -ItemType Directory -Force -Path $RunRoot, $ResultRoot, $LogRoot | Out-Null

$EventsCsv = Join-Path $ResultRoot "campaign_events.csv"
"timestamp,phase,event,exit_code,log_path" | Set-Content -Path $EventsCsv -Encoding utf8

function Write-Event {
  param([string]$Phase, [string]$Event, [string]$ExitCode = "", [string]$LogPath = "")
  $timestamp = (Get-Date).ToString("s")
  Add-Content -Path $EventsCsv -Value "$timestamp,$Phase,$Event,$ExitCode,$LogPath"
}

function Run-PythonStep {
  param([string]$Phase, [string[]]$PythonArgs)
  $logPath = Join-Path $LogRoot ($Phase + ".log")
  Write-Event -Phase $Phase -Event "started" -LogPath $logPath
  & python @PythonArgs *> $logPath
  $exitCode = $LASTEXITCODE
  Write-Event -Phase $Phase -Event "finished" -ExitCode ([string]$exitCode) -LogPath $logPath
  if ($exitCode -ne 0) {
    throw "Phase $Phase failed with exit code $exitCode. See $logPath"
  }
}

if ($WaitForPid -gt 0) {
  Write-Event -Phase "preflight" -Event "waiting_for_pid_$WaitForPid"
  try {
    Wait-Process -Id $WaitForPid
    Write-Event -Phase "preflight" -Event "pid_$WaitForPid_finished"
  } catch {
    Write-Event -Phase "preflight" -Event "pid_$WaitForPid_not_running"
  }
}

Run-PythonStep -Phase "phase2_microtrench_regimes_100A_fast" -PythonArgs @(
  "src\run_native_microtrench_regime_sweep.py",
  "--output-root", (Join-Path $RunRoot "phase2_microtrench_regimes"),
  "--results", (Join-Path $ResultRoot "phase2_microtrench_regimes"),
  "--max-time-s", "96",
  "--chunk-time-s", "12",
  "--overetch-fraction", "0.20",
  "--rays-per-point", "40",
  "--num-threads", ([string]$NumThreads),
  "--flux-engine", $FluxEngine,
  "--silicon-buffer-nm", ([string]$SiliconBufferNm),
  "--no-volume-export"
)

Run-PythonStep -Phase "phase3_dsd_100A_screening" -PythonArgs @(
  "src\run_native_dsd_pcm_sweep.py",
  "--design", "designs\dsd_17_runs.csv",
  "--output-root", (Join-Path $RunRoot "phase3_native_dsd_screening"),
  "--results", (Join-Path $ResultRoot "phase3_native_dsd_screening"),
  "--max-time-s", "170",
  "--chunk-time-s", "12",
  "--overetch-fraction", "0.15",
  "--rays-per-point", "20",
  "--max-reflections", "1",
  "--num-threads", ([string]$NumThreads),
  "--flux-engine", $FluxEngine,
  "--x-samples-per-window", "17",
  "--silicon-buffer-nm", ([string]$SiliconBufferNm),
  "--no-volume-export"
)

$DesignPath = Join-Path $Root "designs\dsd_17_runs.csv"
$DsdSummary = Join-Path $ResultRoot "phase3_native_dsd_screening\native_dsd_summary.csv"
$FollowupDesign = Join-Path $ResultRoot "phase4_followup_design.csv"
$SelectedFollowups = Join-Path $ResultRoot "selected_followups.csv"
@'
from pathlib import Path
import sys
import pandas as pd

design_path = Path(sys.argv[1])
summary_path = Path(sys.argv[2])
followup_design_path = Path(sys.argv[3])
selected_path = Path(sys.argv[4])

design = pd.read_csv(design_path)
summary = pd.read_csv(summary_path)
if summary.empty:
    design.head(0).to_csv(followup_design_path, index=False)
    pd.DataFrame().to_csv(selected_path, index=False)
    raise SystemExit(0)

summary = summary.copy()
summary["safe_recess"] = summary["final_silicon_recess_max_nm"].fillna(1e9) <= 20.0
summary["clear_signal"] = summary["final_oxide_clear_pct_max_window"].fillna(0.0) > 0.0
summary["landing_score"] = (
    summary["final_oxide_clear_pct_max_window"].fillna(0.0)
    - 2.0 * summary["final_silicon_recess_max_nm"].fillna(0.0)
    + 0.1 * summary["oxide_etch_rate_A_per_s_mean_window"].fillna(0.0)
)

selected = []
def add(label, rows):
    if rows.empty:
        return
    row = rows.iloc[0].copy()
    row["selection_reason"] = label
    selected.append(row)

add("center", summary[summary["run_id"].astype(str) == "run_001"])
add("best_safe_landing", summary[summary["safe_recess"] & summary["clear_signal"]].sort_values("landing_score", ascending=False))
add("fastest_safe", summary[summary["safe_recess"]].sort_values("oxide_etch_rate_A_per_s_mean_window", ascending=False))
add("promising_slow_or_underetched", summary.sort_values(["final_oxide_remaining_mean_nm", "oxide_etch_rate_A_per_s_mean_window"], ascending=[True, False]))

selected_df = pd.DataFrame(selected).drop_duplicates(subset=["run_id"], keep="first") if selected else pd.DataFrame()
selected_df.to_csv(selected_path, index=False)
if selected_df.empty:
    design.head(0).to_csv(followup_design_path, index=False)
else:
    run_ids = selected_df["run_id"].astype(str).str.replace("run_", "", regex=False).astype(int)
    design[design["run_id"].astype(int).isin(set(run_ids))].to_csv(followup_design_path, index=False)
'@ | python - $DesignPath $DsdSummary $FollowupDesign $SelectedFollowups
Write-Event -Phase "phase4_select_followups" -Event "finished" -ExitCode "0" -LogPath $SelectedFollowups

if ((Test-Path $FollowupDesign) -and ((Import-Csv $FollowupDesign).Count -gt 0)) {
  Run-PythonStep -Phase "phase4_selected_confirmations_100A" -PythonArgs @(
    "src\run_native_dsd_pcm_sweep.py",
    "--design", $FollowupDesign,
    "--output-root", (Join-Path $RunRoot "phase4_selected_confirmations"),
    "--results", (Join-Path $ResultRoot "phase4_selected_confirmations"),
    "--max-time-s", "190",
    "--chunk-time-s", "12",
    "--overetch-fraction", "0.15",
    "--rays-per-point", "120",
    "--max-reflections", "2",
    "--num-threads", ([string]$NumThreads),
    "--flux-engine", $FluxEngine,
    "--x-samples-per-window", "41",
    "--silicon-buffer-nm", ([string]$SiliconBufferNm),
    "--final-flux"
  )
} else {
  Write-Event -Phase "phase4_selected_confirmations_100A" -Event "skipped_no_selected_followups"
}

Write-Event -Phase "campaign" -Event "complete"
