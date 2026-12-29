<#
.SYNOPSIS
  Tiered verification & isolated dev-server helper for SlopeVision Orca worktrees.
.EXAMPLE
  .\scripts\orca_verify.ps1 -Tier L0
  .\scripts\orca_verify.ps1 -Tier L1
  .\scripts\orca_verify.ps1 -Tier L2
  .\scripts\orca_verify.ps1 -Tier Serve
#>
param(
  [ValidateSet('L0', 'L1', 'L2', 'Serve')]
  [string]$Tier = 'L0',
  [int]$Port = 0
)

$ErrorActionPreference = 'Stop'
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'

$py = 'D:\anacondada\ana\python.exe'
if (-not (Test-Path $py)) {
  $pyCmd = Get-Command python -ErrorAction SilentlyContinue
  $py = if ($pyCmd) { $pyCmd.Source } else { 'python' }
}

function Invoke-Step([string]$Label, [string[]]$ArgsList) {
  Write-Host "`n==> [$Label] $py $($ArgsList -join ' ')" -ForegroundColor Cyan
  & $py @ArgsList
  if ($LASTEXITCODE -ne 0) {
    throw "Step '$Label' failed with exit code $LASTEXITCODE"
  }
}

if ($Tier -eq 'Serve') {
  if ($Port -le 0) {
    $Port = if (Test-Path '.orca-port') { [int]((Get-Content '.orca-port' -Raw).Trim()) } else { 8000 }
  }
  Write-Host "Starting SlopeVision API on http://127.0.0.1:$Port (routes: /, /live, /live?src=dccrp, /recon)" -ForegroundColor Green
  & $py -m uvicorn slopevision.api:app --host 127.0.0.1 --port $Port
  exit $LASTEXITCODE
}

# L0: Fast deterministic unit tests (< 5s, pure CPU)
Invoke-Step 'L0-unittest' @('-m', 'unittest', 'test_visual_semantic.py', 'test_upgrades.py', 'test_viewer3d.py', 'test_phone_input.py', 'test_photo_recon.py', 'test_rtk_dashboard.py')

if ($Tier -in @('L1', 'L2')) {
  # L1: Synthetic full pipeline + drift ablation + rainfall stress optical flow (~30s, pure CPU)
  Invoke-Step 'L1-synth' @('test_synth.py')
  Invoke-Step 'L1-drift' @('test_drift.py')
  Invoke-Step 'L1-flow-stress' @('bench/flow_demo.py', '--stress')
}

if ($Tier -eq 'L2') {
  # L2: CPU real/rendered benchmarks (COLMAP+SGBM + DCCRP outdoor RTK if data/dccrp present)
  Invoke-Step 'L2-colmap-rendered' @(
    'bench/benchmark.py',
    '--session', 'examples/rendered_close',
    '--layout', 'examples/rendered_close/layout.json',
    '--truth', 'bench/truth/rendered_close.json',
    '--backends', 'colmap',
    '--out', 'bench/runs/verify_colmap'
  )
  if (Test-Path 'data\dccrp\extracted\04_Motion_Experiment') {
    Invoke-Step 'L2-dccrp-rtk' @(
      'bench/dccrp_rtk.py',
      '--root', 'data/dccrp/extracted',
      '--out-png', 'output/dccrp/verify_dccrp.png'
    )
  } else {
    Write-Host "Skipping L2-dccrp-rtk: data\dccrp\extracted\04_Motion_Experiment not found." -ForegroundColor Yellow
  }
}

Write-Host "`nAll checks for tier $Tier PASSED." -ForegroundColor Green
