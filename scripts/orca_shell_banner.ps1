$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
if ((Test-Path 'D:\orca\resources\bin') -and (($env:PATH -split ';') -notcontains 'D:\orca\resources\bin')) {
  $env:PATH = "D:\orca\resources\bin;$env:PATH"
}

$port = if (Test-Path '.orca-port') { (Get-Content '.orca-port' -Raw).Trim() } else { '8000' }
$py   = if (Test-Path 'D:\anacondada\ana\python.exe') { 'D:\anacondada\ana\python.exe' } else { 'python' }
$branch = (git rev-parse --abbrev-ref HEAD 2>$null)

Write-Host "SlopeVision Worktree Ready | Branch: $branch | Port: $port | Python: $py" -ForegroundColor Cyan
Write-Host "Quick commands: .\scripts\orca_verify.ps1 -Tier L0|L1|L2|Serve" -ForegroundColor DarkGray
