# Double-click menu for the Qwen4-35B-FP8 TensorFold Windows ARM64 port.
# Compatible with Windows PowerShell 5.1 AND PowerShell 7+:
#   * the child powershell is picked by $PSVersionTable.PSEdition (Core = PS7, else PS5.1);
#   * Invoke-WebRequest always passes -UseBasicParsing (PS5.1 has no IE engine);
#   * curl is only ever called as curl.exe (PS5.1 aliases curl to Invoke-WebRequest);
#   * this file is UTF-8 with BOM + CRLF so PS5.1 decodes it correctly.
# Child processes are started with the .NET API and WaitForExit() on the direct child only:
# Windows PowerShell 5.1's Start-Process -Wait deadlocks on the detached server grandchild.
# Options 1 and 3 ask which drafting mode to start with: MTP (the default), the external DFlash2
# drafter, or follow .env. -DraftMode mtp|dflash2|env forces it without asking; a non-interactive
# run (-MenuChoice given, no -DraftMode) keeps the classic behaviour and follows .env.
param(
  [string]$MenuChoice = '',
  [string]$StartScript = 'start.ps1',
  [string]$StopScript = 'stop.ps1',
  [string]$DraftMode = ''
)

$ErrorActionPreference = 'Continue'
$Root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$StartPath = if ([System.IO.Path]::IsPathRooted($StartScript)) { $StartScript } else { Join-Path $Root $StartScript }
$StopPath = if ([System.IO.Path]::IsPathRooted($StopScript)) { $StopScript } else { Join-Path $Root $StopScript }

# A [menu]-prefixed message with an optional console colour.
function Say {
  param([string]$Msg, [string]$Color = '')
  if ($Color) { Write-Host "[menu] $Msg" -ForegroundColor $Color }
  else { Write-Host "[menu] $Msg" }
}

# Read MODEL_DIR / PORT from .env (regex only, never executed) for status + the download target.
# First run: seed .env from the shipped .env.example_windows so there is a real file to edit; an existing .env is never touched.
$ModelDir = ''
$Port = '8888'
$EnvFile = Join-Path $Root '.env'
$EnvExample = Join-Path $Root '.env.example_windows'
if (-not (Test-Path -LiteralPath $EnvFile) -and (Test-Path -LiteralPath $EnvExample)) {
  Copy-Item -LiteralPath $EnvExample -Destination $EnvFile
  Say 'no .env found: created it from .env.example_windows - edit MODEL_DIR before the first run' Yellow
}
if (Test-Path -LiteralPath $EnvFile) {
  foreach ($line in (Get-Content -LiteralPath $EnvFile)) {
    if ($line -match '^\s*MODEL_DIR\s*=\s*(.+?)\s*$') { $ModelDir = $Matches[1].Trim('"').Trim("'") }
    if ($line -match '^\s*PORT\s*=\s*([0-9]+)') { $Port = $Matches[1] }
  }
}

function Invoke-Child {
  param([string]$Script, [string[]]$Arguments)
  if (-not (Test-Path -LiteralPath $Script)) {
    Say "missing child script: $Script" Red
    return 1
  }
  # PS5/PS7: run the child under the same edition that is running this menu.
  if ($PSVersionTable.PSEdition -eq 'Core') { $psExe = [Environment]::ProcessPath }
  else { $psExe = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe' }
  $argLine = '-NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $Script
  foreach ($a in $Arguments) {
    if ($a -match '[\s"]') { $argLine += ' "{0}"' -f ($a -replace '"', '\"') }
    else { $argLine += " $a" }
  }
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $psExe
  $psi.Arguments = $argLine
  $psi.WorkingDirectory = $Root
  $psi.UseShellExecute = $false
  $proc = [System.Diagnostics.Process]::Start($psi)
  $proc.WaitForExit()
  return $proc.ExitCode
}

# Resolve the drafting mode for options 1/3: -DraftMode wins; a non-interactive run (-MenuChoice given,
# no -DraftMode) keeps the classic behaviour and follows .env; an interactive run asks. MTP and DFlash2
# are mutually exclusive (the engine refuses --mtp-confidence together with --drafter), so the choice
# picks one of the three entry scripts: start-mtp.ps1, start-dflash2.ps1, or plain start.ps1.
function Choose-DraftMode {
  $dm = "$DraftMode".Trim().ToLowerInvariant()
  if ($dm) {
    if ($dm -notin @('mtp', 'dflash2', 'env')) {
      Say "unknown -DraftMode '$DraftMode': use mtp, dflash2 or env" Red
      return 'env'
    }
    return $dm
  }
  if ($MenuChoice) { return 'env' }
  Write-Host ''
  Say 'draft mode for this start:'
  Say '  m) MTP      the built-in drafts of the checkpoint (default)'
  Say '  d) DFlash2  the external drafter from DFLASH_DIR in .env'
  Say '  e) .env     follow DRAFTS / DFLASH in .env'
  $answer = (Read-Host '[menu] mode [m/d/e, Enter = m]').Trim().ToLowerInvariant()
  switch ($answer) {
    'd' { return 'dflash2' }
    'e' { return 'env' }
    default {
      if ($answer -and $answer -ne 'm') { Say "unknown mode '$answer', using MTP" Yellow }
      return 'mtp'
    }
  }
}

# Map the resolved mode to the entry script. An explicit -StartScript override always wins.
function Get-DraftStartPath {
  param([string]$Mode)
  if ($StartScript -ne 'start.ps1') { return $StartPath }
  switch ($Mode) {
    'mtp'     { return (Join-Path $Root 'start-mtp.ps1') }
    'dflash2' { return (Join-Path $Root 'start-dflash2.ps1') }
    default   { return $StartPath }
  }
}

# Update (or append) one KEY=value line in .env so a download target chosen here is what start.ps1 reads later.
# Written as UTF-8 without BOM; the file is parsed by regex everywhere, never executed.
function Set-EnvValue {
  param([string]$Key, [string]$Value)
  if (-not (Test-Path -LiteralPath $EnvFile)) {
    if (Test-Path -LiteralPath $EnvExample) { Copy-Item -LiteralPath $EnvExample -Destination $EnvFile }
    else { New-Item -ItemType File -Path $EnvFile -Force | Out-Null }
  }
  $lines = @(Get-Content -LiteralPath $EnvFile)
  $pattern = '^\s*(?:export\s+)?' + [regex]::Escape($Key) + '\s*='
  $replaced = $false
  for ($i = 0; $i -lt $lines.Count; $i++) {
    if ($lines[$i] -match $pattern) { $lines[$i] = "$Key=$Value"; $replaced = $true; break }
  }
  if (-not $replaced) { $lines += "$Key=$Value" }
  $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
  [System.IO.File]::WriteAllLines($EnvFile, $lines, $utf8NoBom)
}

function Show-Status {
  $engine = Join-Path $Root 'TensorFold\dist\native\bin\tensorfold-native.exe'
  if (Test-Path -LiteralPath $engine) { Say "engine    OK    $engine" }
  else { Say "engine    MISSING  $engine" Red }
  if (Test-Path -LiteralPath (Join-Path $ModelDir 'config.json')) { Say "weights   OK    $ModelDir" }
  else { Say "weights   MISSING  $ModelDir  (menu 4)" Yellow }
  $state = Join-Path $Root '.state\server.pid'
  $pidValue = 0; $running = $false
  if (Test-Path -LiteralPath $state) {
    if ([int]::TryParse((Get-Content -LiteralPath $state -Raw).Trim(), [ref]$pidValue)) {
      $running = [bool](Get-Process -Id $pidValue -ErrorAction SilentlyContinue)
    }
  }
  if ($running) { Say "server    running  PID $pidValue" }
  else { Say "server    not running  (menu 1)" Yellow }
  $health = 'no'
  if ($running) {
    try {
      $response = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 3
      $health = "$($response.StatusCode)"
    } catch { $health = 'not ready' }
  }
  Say "API      health: $health   http://127.0.0.1:$Port/v1"
}

function Invoke-Download {
  $dl = Join-Path $Root 'scripts\download-model.ps1'
  if (-not (Test-Path -LiteralPath $dl)) {
    Say 'missing scripts\download-model.ps1' Red
    return
  }
  Write-Host ''
  Say 'download Qwen4-35B-A3B-FP8  (resume on re-run)'
  if ($ModelDir) {
    $target = (Read-Host "[menu] weights directory [Enter = $ModelDir, or type a custom path]").Trim()
    if (-not $target) { $target = $ModelDir }
  } else {
    Say 'MODEL_DIR is not set in .env' Yellow
    $target = (Read-Host '[menu] enter the weights directory').Trim()
  }
  if (-not $target) { Say 'no path given, cancelled' Yellow; return }
  # Relative paths resolve against the project root, so .env and the child script always agree.
  if (-not [System.IO.Path]::IsPathRooted($target)) { $target = Join-Path $Root $target }
  try { $target = [System.IO.Path]::GetFullPath($target) } catch { }
  if ($target -ne $ModelDir) {
    Set-EnvValue -Key 'MODEL_DIR' -Value $target
    $ModelDir = $target
    Say "MODEL_DIR written to .env: $target"
  }
  Say "target: $target"
  $answer = (Read-Host '[menu] start the download? [Y/n]').Trim()
  if ($answer -match '^[nN]') { Say 'cancelled'; return }
  [void](Invoke-Child -Script $dl -Arguments @('-Source', 'auto', '-TargetDir', $target))
}

while ($true) {
  Write-Host ''
  Write-Host '=== Qwen4-35B-FP8 / TensorFold (Windows ARM64) ==='
  Write-Host '  1) Start the server (MTP / DFlash2 / follow .env)'
  Write-Host '  2) Stop the server'
  Write-Host '  3) Restart the server'
  Write-Host '  4) Download the weights (auto HF / ModelScope)'
  Write-Host '  5) Status (engine / weights / server / API)'
  Write-Host '  0) Exit'
  if ($MenuChoice) { $choice = $MenuChoice } else { $choice = Read-Host '  enter a number' }

  switch ("$choice".Trim()) {
    '1' {
      $mode = Choose-DraftMode
      $startPath = Get-DraftStartPath $mode
      $name = [System.IO.Path]::GetFileName($startPath)
      Say "starting $name (first load takes about a minute)..."
      $rc = Invoke-Child -Script $startPath -Arguments @()
      if ($rc -eq 0) { Say 'server started, back to the prompt' Green; exit 0 }
      Say "$name failed" Red
    }
    '2' { [void](Invoke-Child -Script $StopPath -Arguments @()) }
    '3' {
      $mode = Choose-DraftMode
      $startPath = Get-DraftStartPath $mode
      $name = [System.IO.Path]::GetFileName($startPath)
      Say "restarting with $name..."
      $rc = Invoke-Child -Script $startPath -Arguments @('restart')
      if ($rc -eq 0) { Say 'server restarted' Green; exit 0 }
      Say "$name restart failed" Red
    }
    '4' { Invoke-Download }
    '5' { Show-Status }
    '0' { exit 0 }
    default { Say 'invalid choice' Yellow }
  }
  if ($MenuChoice) { exit 0 }
}