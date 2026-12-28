$ErrorActionPreference = 'SilentlyContinue'

# Stop any Uvicorn / Python server still listening on this worktree's assigned port
if (Test-Path '.orca-port') {
  $portText = (Get-Content '.orca-port' -Raw).Trim()
  $port = 0
  if ([int]::TryParse($portText, [ref]$port) -and $port -ge 8000 -and $port -le 8099) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
      if ($c.OwningProcess -gt 0) {
        Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
      }
    }
  }
}
