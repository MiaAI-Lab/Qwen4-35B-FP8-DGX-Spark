# package-release.ps1 — build a reproducible Windows ARM64 release archive for the Qwen4-35B-FP8 port.
#
# Run from the project root (this script lives in scripts\):
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\package-release.ps1
#   powershell ... -Version 2026.12.11        # pin the archive name
#   powershell ... -SkipEngineCheck           # stage without running the engine checks
#
# Pipeline: preflight -> stage allowlist -> GPL guard -> privacy guard -> SHA256SUMS -> zip -> verify.
# Every guard fails closed with an actionable message; nothing is published that could leak a machine
# path or a copyleft binary. The archive mirrors the project layout, so start.ps1 runs from it as-is.
param(
  [string]$Version = '',
  [switch]$SkipEngineCheck
)

$ErrorActionPreference = 'Stop'
# Compress-Archive's progress bar rewrites the console and buries the log.
$ProgressPreference = 'SilentlyContinue'
$Root = Split-Path -Parent $PSScriptRoot
if (-not $Version) { $Version = Get-Date -Format 'yyyy.MM.dd' }
$Name = "Qwen4-35B-FP8-Windows-ARM64-$Version"
$Stage = Join-Path $Root ".build\release-stage\$Name"
$OutDir = Join-Path $Root 'dist-release'
$Zip = Join-Path $OutDir "$Name.zip"

function Say { param([string]$Message) Write-Host "[package] $Message" }
function Fail { param([string]$Message) throw $Message }

if (Test-Path -LiteralPath $Stage) { Remove-Item -LiteralPath $Stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Stage | Out-Null
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# ---- preflight: the engine must exist and be a Windows ARM64 binary ---------------------------------
$engine = Join-Path $Root 'TensorFold\dist\native\bin\tensorfold-native.exe'
if (-not (Test-Path -LiteralPath $engine)) { Fail "engine missing: $engine (run .\scripts\prepare.ps1 first)" }
if (-not $SkipEngineCheck) {
  # Read only the PE header (the engine is ~84 MiB; no need to pull it all into memory).
  $fs = [System.IO.File]::OpenRead($engine)
  try {
    $buf = New-Object byte[] 4096
    $read = $fs.Read($buf, 0, 4096)
    if ($read -lt 64) { Fail 'engine file is too small to be a PE binary' }
    $pe = [BitConverter]::ToInt32($buf, 0x3c)
    if ($pe -lt 0 -or ($pe + 6) -ge $read) { Fail 'engine PE header offset is out of range (not a PE binary?)' }
    $machine = [BitConverter]::ToUInt16($buf, $pe + 4)
    if ($machine -ne 0xaa64) { Fail ('engine is not Windows ARM64: PE machine 0x{0:x4}, expected 0xaa64' -f $machine) }
  } finally { $fs.Dispose() }
  Say 'engine is a Windows ARM64 (sm_121) binary'
  # --version is a safe smoke (it does not create a CUDA context): the exe must run and report a version.
  $verOut = (& $engine --version 2>&1) | Out-String
  if ($LASTEXITCODE -ne 0) { Fail "engine --version failed (exit $LASTEXITCODE): $verOut" }
  if ($verOut -notmatch '\d+\.\d+') { Fail "engine --version did not report a version: $verOut" }
  Say ("engine --version: " + ($verOut.Trim()))
}

# ---- stage the allowlist ----------------------------------------------------------------------------
# Root files, scripts, the engine, the vision DLLs, and the patch provenance record. The model weights
# and the build caches are never staged.
$entries = @()
foreach ($name in @('menu.bat', 'menu.ps1', 'start.ps1', 'start-mtp.ps1', 'start-dflash2.ps1', 'stop.ps1', '.env.example_windows',
                    'README.md', 'README_RTX_Spark.md', 'LICENSE', 'NOTICE')) {
  $entries += @{ From = (Join-Path $Root $name); To = $name }
}
foreach ($name in @('config.ps1', 'prepare.ps1', 'winproc.ps1', 'banner.ps1', 'download-model.ps1',
                    'package-release.ps1', 'apply-windows-patches.ps1')) {
  $entries += @{ From = (Join-Path $Root "scripts\$name"); To = "scripts\$name" }
}
# The README benchmark tables link the SparkDash panels; ship them so the links resolve offline.
foreach ($mode in @('mtp', 'dflash2')) {
  foreach ($panel in @('prose', 'code', 'prefill', 'quality', 'tool_eval_bench')) {
    $entries += @{ From = (Join-Path $Root "results_rtx_spark\$mode\$panel.png"); To = "results_rtx_spark\$mode\$panel.png" }
  }
}
$entries += @{ From = $engine; To = 'TensorFold\dist\native\bin\tensorfold-native.exe' }
foreach ($name in @('turbojpeg.dll', 'webpdecoder.dll', 'tfgrammar.dll', 'vision-libs.lock.json')) {
  $entries += @{ From = (Join-Path $Root "third_party\optional-libs\$name"); To = "third_party\optional-libs\$name" }
}
$applied = Join-Path $Root 'windows_patch\patches\applied.txt'
if (Test-Path -LiteralPath $applied) { $entries += @{ From = $applied; To = 'windows_patch\patches\applied.txt' } }

foreach ($entry in $entries) {
  if (-not (Test-Path -LiteralPath $entry.From)) { Fail "allowlisted file missing: $($entry.From)" }
  $dest = Join-Path $Stage $entry.To
  $parent = Split-Path -Parent $dest
  if ($parent -and -not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
  Copy-Item -LiteralPath $entry.From -Destination $dest -Force
}
Say "staged $($entries.Count) allowlisted files"

# ---- GPL guard: fail closed on any ffmpeg-family binary accidentally staged --------------------------
$block = @(
  '^(avcodec|avdevice|avfilter|avformat|avutil|swresample|swscale|libx264|libx265|libvmaf|libdav1d|libSvtAv1Enc|libvpx|libopus|msvfw32|avicap32|libc\+\+|libiconv|libwinpthread|zlib1)-.*\.dll$',
  '^tfvideo\.dll$'
)
foreach ($file in (Get-ChildItem -LiteralPath $Stage -Recurse -File)) {
  foreach ($pattern in $block) {
    if ($file.Name -match $pattern) { Fail "GPL/blocklisted binary staged: $($file.Name)" }
  }
}
Say 'GPL guard passed'

# ---- privacy guard: no machine-specific paths in published text -------------------------------------
# Deliberately does NOT scan for the bare Windows account name: the fork URL (edisonchan/...) contains
# the local account name as a substring on this machine, so a bare-name check would reject the one
# string that must ship. Scanning the user-profile root catches any real local-user path leak.
$textExt = @('.ps1', '.bat', '.md', '.example', '.patch', '.txt', '.json')
$privacy = @(('D:' + [char]92 + 'llm'), ('C:' + [char]92 + 'Users' + [char]92))
foreach ($file in (Get-ChildItem -LiteralPath $Stage -Recurse -File | Where-Object { $textExt -contains $_.Extension })) {
  $content = [System.IO.File]::ReadAllText($file.FullName)
  foreach ($needle in $privacy) {
    if ($content.IndexOf($needle, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
      Fail "private path in published text $($file.Name): $needle"
    }
  }
}
Say 'privacy guard passed (no machine-specific paths in published text)'

# ---- checksums ---------------------------------------------------------------------------------------
$lines = @()
foreach ($file in (Get-ChildItem -LiteralPath $Stage -Recurse -File | Sort-Object FullName)) {
  $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
  $rel = $file.FullName.Substring($Stage.Length + 1).Replace('\', '/')
  $lines += "$hash  $rel"
}
[System.IO.File]::WriteAllLines((Join-Path $Stage 'SHA256SUMS.txt'), $lines)
Say "SHA256SUMS.txt generated ($($lines.Count) files)"

# ---- zip + verify ------------------------------------------------------------------------------------
if (Test-Path -LiteralPath $Zip) { Remove-Item -LiteralPath $Zip -Force }
Compress-Archive -Path (Join-Path $Stage '*') -DestinationPath $Zip -CompressionLevel Optimal
# The staged start.ps1 must be byte-identical to the worktree copy (catches line-ending drift).
$sourceHash = (Get-FileHash -LiteralPath (Join-Path $Root 'start.ps1') -Algorithm SHA256).Hash
$stagedHash = (Get-FileHash -LiteralPath (Join-Path $Stage 'start.ps1') -Algorithm SHA256).Hash
if ($sourceHash -ne $stagedHash) { Fail 'staged start.ps1 differs from the worktree copy (line-ending drift)' }
Say "OK: $Zip"
Say "files: $($entries.Count) + SHA256SUMS.txt"
