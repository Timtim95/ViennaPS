param(
  [string]$ProjectRoot = "C:\ViennaPS-src\viennaps_multistack_line_etch_dsd",
  [string]$Destination = "C:\ViennaPS-src\viennaps_multistack_line_etch_dsd\release_artifacts\best_current_native_etch_20260513",
  [switch]$Copy
)

$ErrorActionPreference = "Stop"

$packageDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$manifestCsv = Join-Path $packageDir "selected_artifacts.csv"

if (!(Test-Path $manifestCsv)) {
  throw "Cannot find selected_artifacts.csv at $manifestCsv"
}

$rows = Import-Csv $manifestCsv
$paths = New-Object System.Collections.Generic.HashSet[string]
$resolvedProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path

foreach ($row in $rows) {
  foreach ($field in @("run_root_repo")) {
    $value = $row.$field
    if ([string]::IsNullOrWhiteSpace($value)) {
      continue
    }
    $full = Join-Path $ProjectRoot $value
    [void]$paths.Add($full)
  }
}

Write-Host "Selected artifact roots:"
foreach ($path in $paths) {
  if (Test-Path $path) {
    Write-Host "  OK  $path"
  } else {
    Write-Host "  MISS $path"
  }
}

if (!$Copy) {
  Write-Host ""
  Write-Host "Dry run only. Re-run with -Copy to stage these artifacts."
  exit 0
}

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
Copy-Item -LiteralPath $packageDir -Destination (Join-Path $Destination "package_docs") -Recurse -Force

foreach ($path in $paths) {
  if (!(Test-Path $path)) {
    continue
  }
  $resolvedPath = (Resolve-Path -LiteralPath $path).Path
  $relative = $resolvedPath.Substring($resolvedProjectRoot.Length).TrimStart("\", "/")
  $safeName = $relative -replace "[:\\\/]", "__"
  $target = Join-Path $Destination $safeName
  Copy-Item -LiteralPath $path -Destination $target -Recurse -Force
}

Write-Host ""
Write-Host "Staged selected artifacts under:"
Write-Host "  $Destination"
