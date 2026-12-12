# Download the Qwen4-35B-A3B-FP8 checkpoint into a plain directory.
#
# No Hub cache, no .git, no symlinks: the file list is read through the hub API, then every
# blob is fetched with curl straight into -TargetDir with its path preserved. Because the
# files land in place:
#   * re-running resumes (curl -C -) and skips files whose size already matches;
#   * there is no ~/.cache snapshot tree and no symlink farm to clean up.
#
# Two sources serve the same layout:
#   * Hugging Face  -HfRepo  (default Qwen/Qwen4-35B-A3B-FP8)
#   * ModelScope    -MsRepo  (default: same id as -HfRepo; set it when the mirror differs)
#
# Source choice: -Source hf / modelscope puts that source first; -Source auto probes both and
# ranks by ping. Either way the other source stays in the list as a fallback, so a source that
# dies mid-download is switched away from and the transfer resumes. A gated HF repo needs
# -Token (a logged-in `hf` client is NOT required: the token is just an Authorization header).
#
# Nothing is installed on your behalf; curl.exe ships with Windows 10 1803+ / Windows 11.
#
# USAGE
#   powershell -ExecutionPolicy Bypass -File .\scripts\download-model.ps1 -TargetDir <MODEL_DIR>
#   powershell ... -Source modelscope            # force the mirror
#   add -ListOnly to print the file list and total size without downloading anything.

[CmdletBinding()]
param(
  [ValidateSet('auto', 'hf', 'modelscope')]
  [string]$Source = 'auto',
  [string]$HfRepo = 'Qwen/Qwen4-35B-A3B-FP8',
  [string]$MsRepo = '',
  [string]$HfRevision = 'main',
  [string]$MsRevision = 'master',
  [string]$TargetDir = '',
  [string]$Token = '',
  [switch]$ListOnly,
  [int]$Retries = 5
)

$ErrorActionPreference = 'Stop'

function Say { param([string]$m) Write-Host "[download] $m" }
function Bad { param([string]$m) Write-Host "[download] $m" -ForegroundColor Red }
function HumanGiB { param([double]$b) '{0:F2} GiB' -f ($b / 1GB) }

if (-not $MsRepo) { $MsRepo = $HfRepo }
if (-not $TargetDir) {
    Bad '-TargetDir is required: pass the directory the checkpoint should land in (menu.ps1 and prepare.ps1 pass it from MODEL_DIR in .env).'
    exit 1
}

# ------------------------------------------------------------------ dependencies
$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curlCmd) {
  Bad 'curl.exe not found on PATH.'
  Bad 'It is a built-in Windows component (Settings -> Apps -> Optional features -> curl),'
  Bad 'or install it yourself; nothing here installs software for you.'
  exit 1
}
$curl = $curlCmd.Source

$authHeader = @()
if ($Token) { $authHeader = @('-H', "Authorization: Bearer $Token") }

# ------------------------------------------------------------------ source adapters
function Get-SourceBlobs {
  param([string]$Name)
  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  if ($Name -eq 'hf') {
    $url = 'https://huggingface.co/api/models/' + $HfRepo + '/tree/' + $HfRevision + '?recursive=true'
    $raw = & $curl -sSfL @authHeader $url
    if ($LASTEXITCODE -ne 0) {
      if ($LASTEXITCODE -eq 22) { throw "HF list failed (HTTP error): $url - a gated repo needs -Token" }
      throw "HF list failed: $url"
    }
    $json = ($raw | Out-String) | ConvertFrom-Json
    $blobs = @($json | Where-Object { $_.type -eq 'file' } |
      ForEach-Object { [pscustomobject]@{ Path = $_.path; Size = [long]$_.size } } | Sort-Object Path)
  } else {
    $url = 'https://www.modelscope.cn/api/v1/models/' + $MsRepo + '/repo/files?Revision=' +
      [uri]::EscapeDataString($MsRevision) + '&Recursive=True'
    $raw = & $curl -sSfL $url
    if ($LASTEXITCODE -ne 0) { throw "ModelScope list failed: $url" }
    $json = ($raw | Out-String) | ConvertFrom-Json
    $blobs = @($json.Data.Files | Where-Object { $_.Type -eq 'blob' } |
      ForEach-Object { [pscustomobject]@{ Path = $_.Path; Size = [long]$_.Size } } | Sort-Object Path)
  }
  $sw.Stop()
  if ($blobs.Count -eq 0) { throw "$Name returned no files" }
  [pscustomobject]@{ Source = $Name; Blobs = $blobs; Seconds = $sw.Elapsed.TotalSeconds }
}

function Get-SourceUrl {
  param([string]$Name, [string]$Path)
  if ($Name -eq 'hf') { return 'https://huggingface.co/' + $HfRepo + '/resolve/' + $HfRevision + '/' + $Path }
  return 'https://www.modelscope.cn/api/v1/models/' + $MsRepo + '/repo?Revision=' +
    [uri]::EscapeDataString($MsRevision) + '&FilePath=' + [uri]::EscapeDataString($Path)
}

# ------------------------------------------------------------------ latency probe
# ping.exe instead of System.Net.NetworkInformation.Ping: some Windows network stacks and
# proxies block the managed API while ping.exe still gets replies. We parse the English-locale
# latency token only ("time=12ms", plus the "time<1ms" form for LAN-level hosts); a localized
# reply or no reply -> $null, which just ranks that source as "no ping reply".
function Measure-HostLatencyMs {
  param([string]$HostName, [int]$TimeoutMs = 4000)
  try {
    $out = & ping.exe -n 1 -w $TimeoutMs $HostName 2>$null | Out-String
    if ($out -match 'time[=<]\s*(\d+)\s*ms') { return [double]$Matches[1] }
    return $null
  } catch { return $null }
}

# ------------------------------------------------------------------ source order
$candidates = if ($Source -eq 'auto') { @('hf', 'modelscope') }
  elseif ($Source -eq 'hf') { @('hf', 'modelscope') }
  else { @('modelscope', 'hf') }

Say "listing via: $($candidates -join ', ') (first reachable is preferred)"
$probes = @()
foreach ($c in $candidates) {
  try {
    $p = Get-SourceBlobs -Name $c
    $hostName = if ($c -eq 'hf') { 'huggingface.co' } else { 'www.modelscope.cn' }
    $lat = Measure-HostLatencyMs -HostName $hostName
    $latText = if ($null -eq $lat) { 'no ping reply' } else { '{0:N0} ms' -f $lat }
    Say ("  {0}: OK, {1} files, ping {2}, list {3:N1}s" -f $c, $p.Blobs.Count, $latText, $p.Seconds)
    $probes += [pscustomobject]@{ Source = $p.Source; Blobs = $p.Blobs; Seconds = $p.Seconds; LatencyMs = $lat }
  } catch {
    Say "  ${c}: unavailable ($($_.Exception.Message))"
  }
}
if ($probes.Count -eq 0) {
  Bad 'no source reachable. Check network/proxy, or force one: -Source hf | -Source modelscope'
  exit 1
}

# The requested source stays first even if its ping is worse: the caller asked for it.
$preferred = $candidates[0]
$order = @($probes | Sort-Object @{ Expression = { if ($_.Source -eq $preferred) { 0 } else { 1 } } },
  @{ Expression = { if ($null -eq $_.LatencyMs) { [double]::MaxValue } else { $_.LatencyMs } } } |
  ForEach-Object { $_.Source })
Say ("download order: {0}" -f ($order -join ' -> '))

$blobs = ($probes | Where-Object { $_.Source -eq $order[0] } | Select-Object -First 1).Blobs
$total = ($blobs | Measure-Object -Property Size -Sum).Sum
Say "$($blobs.Count) files, total $(HumanGiB $total) -> $TargetDir"
if (-not ($blobs.Path -contains 'config.json')) {
  Write-Host '[download] note: this repo has no config.json; the layout is whatever the hub lists' -ForegroundColor Yellow
}

if ($ListOnly) {
  foreach ($f in $blobs) { '{0,14}  {1}' -f $f.Size, $f.Path }
  return
}

# ------------------------------------------------------------------ download
New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
# Refuse a transfer that cannot fit: check the target drive's free space before moving gigabytes.
$driveRoot = [System.IO.Path]::GetPathRoot($TargetDir)
if ($driveRoot) {
    try {
        $freeBytes = (New-Object System.IO.DriveInfo($driveRoot)).AvailableFreeSpace
        if ($freeBytes -lt $total) {
            Bad "not enough free space on ${driveRoot}: $(HumanGiB $freeBytes) free but $(HumanGiB $total) needed"
            Bad 'free space, or point -TargetDir / MODEL_DIR at a larger drive, then re-run (it resumes)'
            exit 1
        }
        Say "free space on ${driveRoot}: $(HumanGiB $freeBytes) (need $(HumanGiB $total))"
    } catch { Say "could not read free space on ${driveRoot}; continuing (a write failure will surface)" }
}
$i = 0
foreach ($f in $blobs) {
  $i++
  $dest = Join-Path $TargetDir ($f.Path -replace '/', '\')
  $parent = Split-Path -Parent $dest
  if ($parent -and -not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }

  $have = 0
  if (Test-Path -LiteralPath $dest) { $have = (Get-Item -LiteralPath $dest).Length }
  if ($have -eq $f.Size) { Say "[$i/$($blobs.Count)] skip (complete): $($f.Path)"; continue }
  if ($have -gt $f.Size) {
    Say "[$i/$($blobs.Count)] oversized, restarting: $($f.Path)"
    Remove-Item -LiteralPath $dest -Force
    $have = 0
  }

  $ok = $false
  foreach ($srcName in $order) {
    $url = Get-SourceUrl -Name $srcName -Path $f.Path
    for ($attempt = 1; $attempt -le $Retries -and -not $ok; $attempt++) {
      $verb = if ($have -gt 0) { 'resume' } else { 'download' }
      Say ("[$i/$($blobs.Count)] {0} via {1} {2}: {3} (try {4})" -f $verb, $srcName, (HumanGiB $f.Size), $f.Path, $attempt)
      if ($have -gt 0) { & $curl -sSfL -C - --retry 3 -o $dest @authHeader $url }
      else { & $curl -sSfL --retry 3 -o $dest @authHeader $url }
      $rc = $LASTEXITCODE
      $now = if (Test-Path -LiteralPath $dest) { (Get-Item -LiteralPath $dest).Length } else { 0 }
      if ($rc -eq 0 -and $now -eq $f.Size) { $ok = $true } else { $have = $now; Start-Sleep -Seconds 2 }
    }
    if ($ok) { break }
    if ($order.Count -gt 1) { Say "  [$srcName] gave up on $($f.Path), switching source" }
  }
  if (-not $ok) {
    Bad "failed: $($f.Path) (tried $($order -join ' + '), $Retries attempts each)"
    Say 're-run the same command to resume; complete files are skipped'
    exit 1
  }
}

# ------------------------------------------------------------------ sanity check
$shards = @(Get-ChildItem -LiteralPath $TargetDir -Filter '*.safetensors' -Recurse -File -ErrorAction SilentlyContinue)
if ($shards.Count -eq 0) { Bad "no *.safetensors under $TargetDir - the download did not produce a checkpoint"; exit 1 }
$got = ($shards | Measure-Object -Property Length -Sum).Sum
Say ("OK: {0} shards, {1} on disk at {2}" -f $shards.Count, (HumanGiB $got), $TargetDir)
if ($got -ne $total) { Write-Host '[download] warning: on-disk tensor bytes differ from the manifest total' -ForegroundColor Yellow }
Say 'point MODEL_DIR at this path (menu option 4 offers to write it into .env)'
exit 0
