$ErrorActionPreference = 'Stop'

# Resolve primary repository checkout path (works both inside Orca hooks and standalone runs)
$root = $env:ORCA_ROOT_PATH
if (-not $root) {
  $commonDir = (git rev-parse --path-format=absolute --git-common-dir 2>$null)
  if ($commonDir) {
    $root = Split-Path ($commonDir.Trim()) -Parent
  } else {
    $root = (Get-Location).Path
  }
}
$wt   = (Get-Location).Path
$name = if ($env:ORCA_WORKSPACE_NAME) { $env:ORCA_WORKSPACE_NAME } else { Split-Path $wt -Leaf }

# 1. Ensure isolated mutable output/cache directories exist in this worktree
foreach ($d in @('workspace', 'output', 'bench\runs')) {
  if (-not (Test-Path $d)) {
    New-Item -ItemType Directory -Path $d -Force | Out-Null
  }
}

# 2. Fallback NTFS Junction for read-only data/ if not already linked by worktree.sharedDirectories
$srcData = Join-Path $root 'data'
if (-not (Test-Path 'data') -and (Test-Path $srcData)) {
  New-Item -ItemType Junction -Path 'data' -Target $srcData | Out-Null
}

# 3. Copy lightweight live_series.json cache (3.7 MB) to skip ~10s ray-marching on /live startup
$srcLive = Join-Path $root 'workspace\live_series.json'
$dstLive = 'workspace\live_series.json'
if ((Test-Path $srcLive) -and -not (Test-Path $dstLive)) {
  Copy-Item -Path $srcLive -Destination $dstLive -Force
}

# 4. Assign deterministic per-worktree HTTP port (main = 8000, linked worktrees = 8001-8099)
if ($wt.TrimEnd('\') -ieq $root.TrimEnd('\')) {
  $port = 8000
} else {
  $bytes = [System.Text.Encoding]::UTF8.GetBytes($name)
  $md5   = [System.Security.Cryptography.MD5]::Create()
  try {
    $hash = [System.BitConverter]::ToUInt32($md5.ComputeHash($bytes), 0) % 99
  } finally {
    $md5.Dispose()
  }
  $port = 8001 + $hash
}
Set-Content -Path '.orca-port' -Value $port -Encoding ASCII

# 5. Locate preferred Python 3.12 runtime
$py = 'D:\anacondada\ana\python.exe'
if (-not (Test-Path $py)) {
  $pyCmd = Get-Command python -ErrorAction SilentlyContinue
  $py = if ($pyCmd) { $pyCmd.Source } else { 'python' }
}

# 6. Write local gitignored env helper
@(
  "SLOPEVISION_PORT=$port"
  "KMP_DUPLICATE_LIB_OK=TRUE"
  "SLOPEVISION_PYTHON=$py"
) | Set-Content -Path '.env.orca.local' -Encoding ASCII

# 7. Fast runtime smoke check (< 2s)
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
& $py -c "import cv2, pycolmap, fastapi, torch; print('SlopeVision setup OK | port=$port | cuda=' + str(torch.cuda.is_available()))"
if ($LASTEXITCODE -ne 0) {
  throw "Python environment smoke check failed (exit $LASTEXITCODE)."
}
