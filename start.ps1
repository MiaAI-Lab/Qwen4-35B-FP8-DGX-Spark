# Serve Qwen4-35B-FP8 with TensorFold's Zig engine on one RTX Spark, natively on Windows 11 ARM64: launches
# tensorfold-native serve on port 8888 with the flashnext CUDA engine (the checkpoint's own MTP drafts through
# TF_FLASHNEXT_*), waits until the OpenAI API answers /v1/models, then runs a smoke test. Stop it with .\stop.ps1.
#
# This script only starts the server. It never builds, patches or fetches anything; the build lives in
# .\scripts\prepare.ps1. A start whose binary or checkpoint is missing says so and exits.
#
# Anti-pollution, both directions (see the header of scripts\config.ps1): BEFORE the server is launched, config.ps1
# has wiped every recipe, engine and CUDA-family variable and rebuilt the settings from .env, so the server process
# starts from .env plus this recipe's seeded defaults and nothing else. And the whole process environment is
# snapshotted before config.ps1 loads and handed back in a finally on every exit path — after a start (or a refusal)
# the calling shell is byte-for-byte what it was: no recipe variable, no seeded default, no PATH entry left behind.
# The running server keeps the clean environment it inherited at CreateProcess; the shell never needs it.
#
# Usage: .\start.ps1 [restart] [extra tensorfold-native serve flags]
#   .\start.ps1                          # 4 windows at once, a 524,288-token window, MTP drafts
#   .\start.ps1 restart                  # stop, then start again; the new arguments are checked before stopping
#   .\start.ps1 restart --parallel 2 --context 131072   # serve flags after 'restart' win over the defaults
# Extra arguments go to tensorfold-native serve after the defaults, so they win.
# -DraftMode mtp / -DraftMode dflash2 forces the drafting mode and overrides .env (mtp = the built-in MTP
# drafts, dflash2 = the external DFlash2 drafter); omit it to follow .env. start-mtp.ps1 / start-dflash2.ps1
# are thin wrappers around exactly these two.
# Settings (scripts/config.ps1). The entry wipe clears every environment variable this recipe, the engine or CUDA
# owns before anything is read, so the only sources of truth are .env and these two documented channels:
#   serving  CONTEXT, PARALLEL, MAX_TOKENS, THINKING, DRAFTS, DFLASH, DFLASH_DIR, VISION, VISION_URLS,
#            VISION_MAX_IMAGES, TEMPERATURE, TOP_P, TOP_K, SERVED_NAME, HOST, PORT   → set in .\.env
#   files    MODEL_DIR, KERNEL_CACHE, STATE_DIR                                       → set in .\.env
#   per-run  FOREGROUND=1, DRY_RUN=1, MEM_CHECK=0, MEM_NEED_GIB, MEM_FLOOR_GIB, WAIT_TIMEOUT, STOP_TIMEOUT
#            → honoured when typed in the environment right before the call (they cannot misdirect the server
#              silently; $env:DRY_RUN=1; .\start.ps1 prints the command and exits)
#   full override hatch, for a deliberate one-off:  $env:TF_KEEP_ENV=1 skips the wipe entirely, e.g.
#            $env:TF_KEEP_ENV=1; $env:VISION=0; .\start.ps1 restart   # text only, this call, on purpose
#   engine   every TENSORFOLD_*, TF_FLASHNEXT_* and TF_QMMF_* variable reaches the server (config.ps1 seeds them
#            from the Linux recipe's defaults; the server is a child of this shell)
param(
    [string]$DraftMode = '',
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$ExtraArgs
)

# ---- environment snapshot -------------------------------------------------------------------------
# The whole process environment is snapshotted here — before config.ps1 loads anything — and handed back by
# the finally at the bottom of this file on every exit path (see the header). The definitions live above the
# dot-source on purpose, so the snapshot truly predates everything this recipe owns. Restore removes the names
# that appeared since the snapshot and re-applies every name that changed or went away; environment names are
# case-insensitive on Windows, and a PowerShell hashtable compares them case-insensitively.
function Get-TfEnvSnapshot {
    $snap = @{}
    foreach ($e in [Environment]::GetEnvironmentVariables().GetEnumerator()) { $snap[[string]$e.Key] = [string]$e.Value }
    return $snap
}
function Restore-TfEnv($Snap) {
    if (-not $Snap) { return }
    foreach ($e in @([Environment]::GetEnvironmentVariables().GetEnumerator())) {
        if (-not $Snap.ContainsKey([string]$e.Key)) { [Environment]::SetEnvironmentVariable([string]$e.Key, $null) }
    }
    foreach ($e in $Snap.GetEnumerator()) {
        if ([Environment]::GetEnvironmentVariable([string]$e.Key) -ne [string]$e.Value) {
            [Environment]::SetEnvironmentVariable([string]$e.Key, [string]$e.Value)
        }
    }
}

$tfSnap = Get-TfEnvSnapshot
$tfPwd = $null
try { $tfPwd = (Get-Location -PSProvider FileSystem).ProviderPath } catch { }
$tfEap = $ErrorActionPreference
$tfConsole = $null
try { $tfConsole = [Console]::OutputEncoding } catch { }

# Everything from here to the end of this file runs inside this try; the finally returns the shell untouched.
try {

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
. (Join-Path $PSScriptRoot 'scripts\config.ps1')
. (Join-Path $PSScriptRoot 'scripts\winproc.ps1')
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

function Show-Usage {
    Get-Content -LiteralPath $PSCommandPath | Select-Object -Skip 1 | ForEach-Object {
        if ($_ -notmatch '^#') { return }
        $_ -replace '^# ?', ''
    } | Out-String | Write-Host
}

$MODE = 'start'
$userArgs = @()
if ($ExtraArgs.Count -gt 0) {
    if ($ExtraArgs[0] -eq 'restart') { $MODE = 'restart'; $userArgs = @($ExtraArgs | Select-Object -Skip 1) }
    elseif ($ExtraArgs[0] -eq 'help') { Show-Usage; exit 0 }
    else { $userArgs = $ExtraArgs }
}
foreach ($a in $userArgs) { if ($a -eq '-h' -or $a -eq '--help') { Show-Usage; exit 0 } }

# -DraftMode forces the drafting mode and overrides .env: 'mtp' = the checkpoint's built-in MTP drafts,
# 'dflash2' = the external DFlash2 drafter (DFLASH_DIR from .env). Omit it (or 'auto') to follow .env.
switch ("$DraftMode".Trim().ToLowerInvariant()) {
    ''        { }
    'auto'    { }
    'mtp'     { $DRAFTS = '1'; $DFLASH = '0' }
    'dflash2' { $DRAFTS = '1'; $DFLASH = '1' }
    default   { Die "unknown -DraftMode '$DraftMode': use mtp, dflash2, or omit to follow .env" }
}

if ($CONTEXT -notmatch '^[1-9][0-9]*$' -or [int64]$CONTEXT -gt 1048576) { Die "CONTEXT is a token count up to 1048576 (the model's window), not $CONTEXT" }
if ($PARALLEL -notmatch '^([1-9]|1[0-6])$') { Die "PARALLEL is 1 to 16, not $PARALLEL" }
if ($MAX_TOKENS -notmatch '^[1-9][0-9]*$') { Die "MAX_TOKENS is a token count, not $MAX_TOKENS" }
foreach ($v in @('THINKING', 'DRAFTS', 'VISION', 'VISION_URLS', 'DFLASH')) {
    $val = (Get-Variable -Name $v -ValueOnly)
    if ($val -notmatch '^[01]$') { Die "$v is 0 or 1, not $val" }
}
if ($KV_DTYPE -notmatch '^(bf16|fp8)$') { Die "KV_DTYPE is bf16 or fp8, not $KV_DTYPE" }
$DRY = 0
if ((Setting 'DRY_RUN' '0') -eq '1') { $DRY = 1 }

$SERVE_ARGS = [System.Collections.Generic.List[string]]::new()
foreach ($pair in @(@('--context', $CONTEXT), @('--parallel', $PARALLEL), @('--max-tokens', $MAX_TOKENS),
        @('--temperature', $TEMPERATURE), @('--top-p', $TOP_P), @('--top-k', $TOP_K))) {
    $SERVE_ARGS.Add($pair[0]); $SERVE_ARGS.Add($pair[1])
}
$SERVE_ARGS.Add('--kv-cache'); $SERVE_ARGS.Add($KV_DTYPE)
if ($THINKING -eq '1') { $SERVE_ARGS.Add('--thinking') } else { $SERVE_ARGS.Add('--no-thinking') }
if ($DRAFTS -eq '0') {
    $SERVE_ARGS.Add('--no-drafts')
} elseif ($DFLASH -eq '1') {
    # The external DFlash2 drafter: its own checkpoint directory, tapped at layer 6, and the decode graph is
    # switched off for it (the Linux recipe's DFLASH=1 does exactly this).
    $SERVE_ARGS.Add('--drafter'); $SERVE_ARGS.Add($DFLASH_DIR)
    $env:TF_FLASHNEXT_TAP = '6'; $env:TF_FLASHNEXT_DECODE_GRAPH = '0'
}
if ($VISION -eq '1') {
    $SERVE_ARGS.Add('--vision')
    if ($VISION_URLS -eq '1') { $SERVE_ARGS.Add('--vision-urls') }
    if ($VISION_MAX_IMAGES) { $SERVE_ARGS.Add('--vision-max-images'); $SERVE_ARGS.Add($VISION_MAX_IMAGES) }
}

function Get-DraftsLabel {
    if ($DRAFTS -eq '0') { return 'off' }
    if ($DFLASH -eq '1') { return 'DFlash2' }
    return 'MTP'
}

# The last value a flag carries: the defaults first, the user's arguments last (so they win), as bash's arg_value did.
function Get-ArgValue([string]$Flag) {
    $all = @($SERVE_ARGS) + @($userArgs)
    $value = ''
    for ($i = 0; $i -lt $all.Count; $i++) {
        if ($all[$i] -eq $Flag) { $value = if ($i + 1 -lt $all.Count) { $all[$i + 1] } else { '' } }
        elseif ($all[$i].StartsWith("$Flag=")) { $value = $all[$i].Substring($Flag.Length + 1) }
    }
    return $value
}

$API_HOST = $BIND_HOST
if ($BIND_HOST -eq '0.0.0.0' -or $BIND_HOST -eq '::') { $API_HOST = '127.0.0.1' }
if ($API_HOST -match ':') { $API_HOST = "[$API_HOST]" }
$URL = "http://${API_HOST}:$PORT"

# The running server, by the PID file the launch writes and the process behind it. The process counts as this
# project's server only when it runs this project's executable: a pid reused by another project's
# tensorfold-native.exe (every TensorFold recipe's server has the same name) must not read as "already running".
function Get-ServerProcess {
    if (-not (Test-Path -LiteralPath $PID_FILE)) { return $null }
    $text = ''
    try { $text = (Get-Content -LiteralPath $PID_FILE -Raw).Trim() } catch { return $null }
    if ($text -notmatch '^[0-9]+$') { return $null }
    $proc = Get-Process -Id ([int]$text) -ErrorAction SilentlyContinue
    if (-not $proc) { return $null }
    if ($proc.ProcessName -ne [System.IO.Path]::GetFileNameWithoutExtension($SERVER_EXE)) { return $null }
    $exeFull = $null
    try { if (Test-Path -LiteralPath $SERVER_EXE) { $exeFull = (Get-Item -LiteralPath $SERVER_EXE).FullName } } catch { }
    if ($exeFull) {
        $p = $null
        try { $p = $proc.Path } catch { $p = $null }
        if ($p -and ($p -ine $exeFull)) { return $null }
    }
    return $proc
}
function Test-Running { return ($null -ne (Get-ServerProcess)) }

# /v1/models is the readiness endpoint of this build (no /health is served).
function Get-ServedName {
    try {
        $r = Invoke-RestMethod -Uri "$URL/v1/models" -TimeoutSec 5 -ErrorAction Stop
        return $r.data[0].id
    } catch { return $null }
}

$ESC = [char]27
$B = ''; $M = ''; $G = ''; $D = ''; $R = ''
if (-not [Console]::IsOutputRedirected) {
    $B = "$ESC[1m"; $M = "$ESC[1;35m"; $G = "$ESC[1;32m"; $D = "$ESC[2m"; $R = "$ESC[0m"
}
. (Join-Path $PSScriptRoot 'scripts\banner.ps1')
Write-Host ''
Banner
Write-Host "`n$M  Mia's TensorFold Start Script$R"
Write-Host "$D  $MODEL_LABEL · $(Get-ArgValue '--parallel') at once · $(Get-ArgValue '--context')-token window · $KV_DTYPE KV · drafts $(Get-DraftsLabel) · port $PORT$R`n"
$STEPS = 5
function Step([int]$N, [string]$Text) { Write-Host "$M[$N/$STEPS]$R $B$Text$R" }

# The lock: one start.ps1 at a time (bash's flock -n on start.lock).
New-Item -ItemType Directory -Force -Path $KERNEL_CACHE, $STATE_DIR, $LOG_DIR | Out-Null
try {
    $startLock = [System.IO.File]::Open($START_LOCK, [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
} catch {
    Die "another ./start.ps1 is already running; wait for it to finish"
}
if ($DRY -eq 1) { Log "DRY_RUN=1: printing the command; nothing is stopped or started" }

if ($DRY -eq 0 -and $MODE -eq 'start' -and (Test-Running)) {
    $served = Get-ServedName
    if (-not $served) { $served = 'not answering yet' }
    Log "$CONTAINER_NAME is already running (model: $served, port $PORT): nothing to do."
    Log "Use .\start.ps1 restart to restart it, or .\stop.ps1 to stop it."
    exit 0
}

Step 1 "Files: server and checkpoint"
# Check the storage roots before the file tests below: a D: that no longer exists is a config problem, not a
# missing checkpoint. The error names the .env line to change and accepts any drive or folder the user picks.
Assert-StoragePath 'MODEL_DIR' $MODEL_DIR
Assert-StoragePath 'STATE_DIR' $STATE_DIR
Assert-StoragePath 'LOG_DIR' $LOG_DIR
Assert-StoragePath 'KERNEL_CACHE' $KERNEL_CACHE
# Nothing here builds or rewrites the tree; .\scripts\prepare.ps1 owns that. A start assumes the build has already
# happened and just says what is missing.
function Missing([string]$What) { if ($DRY -eq 1) { Warn $What } else { Die $What } }

$haveServer = 1
if (-not (Test-Path -LiteralPath $SERVER_EXE)) {
    $haveServer = 0
    Missing "server $SERVER_EXE missing: run .\scripts\prepare.ps1 first"
}
function Test-OptionalLib([string]$Name) {
    foreach ($d in @($SERVER_LIB, $VISION_LIBS_DIR)) {
        if ($d -and (Test-Path -LiteralPath (Join-Path $d $Name))) { return $true }
    }
    return $false
}
if ($haveServer -eq 1) {
    if (-not (Test-OptionalLib 'tfgrammar.dll')) {
        Warn "no tfgrammar.dll in ${SERVER_LIB} or ${VISION_LIBS_DIR}: structured output and required tool calls answer HTTP 400"
    }
    if ($VISION -eq '1') {
        foreach ($dll in @('turbojpeg.dll', 'webpdecoder.dll')) {
            if (-not (Test-OptionalLib $dll)) {
                Warn "no $dll in ${SERVER_LIB} or ${VISION_LIBS_DIR}: image requests will fail (land the vendored codecs in third_party\optional-libs first)"
            }
        }
    }
}
if ($MEMORY_RESERVE_GIB -ne '2') {
    Warn "MEMORY_RESERVE_GIB=${MEMORY_RESERVE_GIB}: this deployment is tuned for MEMORY_RESERVE_GIB=2 on the 96 GiB GB10"
}
$shards = @()
try { $shards = @(Get-ChildItem -LiteralPath $MODEL_DIR -Filter '*.safetensors' -ErrorAction SilentlyContinue) } catch { }
if (-not (Test-Path -LiteralPath (Join-Path $MODEL_DIR 'config.json')) -or $shards.Count -eq 0) {
    Missing "$MODEL_DIR holds no Qwen4 checkpoint (config.json, *.safetensors): set MODEL_DIR in .env"
}
if ($DFLASH -eq '1' -and -not (Test-Path -LiteralPath (Join-Path $DFLASH_DIR 'config.json'))) {
    Missing "$DFLASH_DIR holds no DFlash2 draft model (config.json): set DFLASH_DIR in .env, or DFLASH=0"
}
if ($haveServer -eq 1) { Log "Server: $SERVER_EXE" }
Log "Checkpoint: $MODEL_DIR ($($shards.Count) shard(s))"

Step 2 "Checks: arguments, previous server, port, memory"
if ($haveServer -eq 1) {
    $errFile = Join-Path $STATE_DIR 'args.err'
    $outFile = Join-Path $STATE_DIR 'args.out'
    $checkArgs = @('serve', (Join-Path $STATE_DIR 'nonexistent-argument-check'), '--name', $SERVED_NAME, '--host', $BIND_HOST, '--port', $PORT) + @($SERVE_ARGS) + @($userArgs)
    $code = [TfWinProc]::Run($SERVER_EXE, (Join-Args $checkArgs), $PSScriptRoot, $outFile, $errFile)
    $errText = if (Test-Path -LiteralPath $errFile) { Get-Content -LiteralPath $errFile -Raw } else { '' }
    if ($code -eq 2 -or $errText -notmatch 'neither a directory') {
        if ($DRY -eq 1) {
            $last = ($errText -split "`n" | Where-Object { $_ -notmatch '^usage:' } | Select-Object -Last 1)
            Warn "DRY_RUN: tensorfold-native rejects these arguments: $last"
        } else {
            [Console]::Error.Write($errText)
            Die "tensorfold-native serve rejects these arguments; nothing was changed"
        }
    }
}
if ($DRY -eq 1) {
    if (Test-Running) { Log "DRY_RUN: $CONTAINER_NAME is running; a real start would stop it first" }
} elseif ($MODE -eq 'restart' -and (Test-Running)) {
    & (Join-Path $PSScriptRoot 'stop.ps1') -KeepEnv
} elseif ($MODE -eq 'start' -and (Test-Running)) {
    Log "A server was left running: stopping it, then starting"
    & (Join-Path $PSScriptRoot 'stop.ps1') -KeepEnv
}
# A PID file whose process is gone is a crash's leftover: keep its log, then drop it.
if ($DRY -eq 0 -and (Test-Path -LiteralPath $PID_FILE) -and -not (Test-Running)) {
    Log "Removing the previous server's record ($PID_FILE)"
    New-Item -ItemType Directory -Force -Path $LOG_DIR | Out-Null
    Remove-Item -LiteralPath $PID_FILE -Force -ErrorAction SilentlyContinue
}
$listener = Get-NetTCPConnection -State Listen -LocalPort $PORT -ErrorAction SilentlyContinue
if ($listener) {
    $who = ($listener | Select-Object -First 1).OwningProcess
    $whoName = (Get-Process -Id $who -ErrorAction SilentlyContinue).ProcessName
    if ($DRY -eq 1) { Log "DRY_RUN: port $PORT is in use" }
    else { Die "port $PORT is already in use: $whoName (pid $who)" }
}
$need_gib = if ($MEM_NEED_GIB) { [int]$MEM_NEED_GIB } else { Get-MemNeedGib (Get-ArgValue '--context') }
$avail_gb = Get-AvailableGib
if ($avail_gb -le 0) {
    Warn "memory reading unavailable (nvidia-smi and CIM both silent): skipping the start gate"
} elseif ($avail_gb -ge $need_gib) {
    Log "Arguments OK, port $PORT free, $avail_gb GiB memory available (this window needs ~$need_gib at start)"
} else {
    $msg = "only $avail_gb GiB memory available; $(Get-ArgValue '--parallel') windows of $(Get-ArgValue '--context') tokens need ~$need_gib"
    if ($DRY -eq 1 -or (Setting 'MEM_CHECK' '1') -eq '0') { Warn $msg } else { Die "$msg (MEM_CHECK=0 starts anyway)" }
}

Step 3 "Launch: server $CONTAINER_NAME"
$launchArgs = @('serve', $MODEL_DIR, '--name', $SERVED_NAME, '--host', $BIND_HOST, '--port', $PORT) + @($SERVE_ARGS) + @($userArgs)
$cmdline = "$SERVER_EXE $(Join-Args $launchArgs)"
Log "tensorfold-native $($cmdline.Substring($SERVER_EXE.Length + 1))"
$engineVars = Get-ServerEnvironment
if ($engineVars.Count -gt 0) { Log "Environment: $($engineVars -join ', ')" }

if ($DRY -eq 1) {
    Write-Host "[dry-run]"
    Write-Host "  $cmdline"
    exit 0
}

$outLog = Join-Path $STATE_DIR 'server.out.log'
$errLog = Join-Path $STATE_DIR 'server.err.log'
# The previous run's output, kept the way `docker logs` was kept before a container was removed.
if ((Test-Path -LiteralPath $outLog) -or (Test-Path -LiteralPath $errLog)) {
    New-Item -ItemType Directory -Force -Path $LOG_DIR | Out-Null
    $saved = Join-Path $LOG_DIR ("{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
    $parts = @()
    foreach ($f in @($outLog, $errLog)) { if (Test-Path -LiteralPath $f) { $parts += (Get-Content -LiteralPath $f -Raw) } }
    [System.IO.File]::WriteAllText($saved, ($parts -join "`n"), (New-Object System.Text.UTF8Encoding($false)))
    Log "Kept the previous server's output: $saved"
}
Remove-Item -LiteralPath $outLog, $errLog -Force -ErrorAction SilentlyContinue

$NOISE = '^\s*$|^=+$|^NVIDIA Release|Copyright|All rights reserved|^\[tensorfold\] [^ ]+ "GET /(health|v1/models|models|metrics|stats|slots)[ ?]'
$script:logPos = 0
function Show-NewLog {
    if (-not (Test-Path -LiteralPath $outLog)) { return }
    $fs = $null
    try {
        $fs = [System.IO.File]::Open($outLog, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        if ($fs.Length -le $script:logPos) { return }
        $fs.Position = $script:logPos
        $reader = New-Object System.IO.StreamReader($fs)
        $text = $reader.ReadToEnd()
        $script:logPos = $fs.Position
        $reader.Dispose()
    } catch { return } finally { if ($fs) { $fs.Dispose() } }
    foreach ($line in ($text -split "`r?`n")) {
        if ($line -eq '') { continue }
        if ($line -match $NOISE) { continue }
        Write-Host "  ${D}│${R} $line"
    }
}

# scripts/winproc.ps1 gives it its own console (hidden): stop.ps1 can then send it the Ctrl+C it handles, and closing
# the window this script ran in does not stop the server. Output goes to the log files the wait loop follows.
$serverPid = [TfWinProc]::Start($SERVER_EXE, (Join-Args $launchArgs), $PSScriptRoot, $outLog, $errLog)
if ($serverPid -lt 0) {
    # The code winproc caught at the failing call — a post-hoc GetLastWin32Error only ever reads the cleanup residue.
    $werr = [TfWinProc]::LastError
    Warn "first launch attempt failed: $([ComponentModel.Win32Exception]::new($werr).Message) [Win32 $werr] (cwd $PSScriptRoot, logs $outLog / $errLog)"
    # Self-heal once: a stale/locked log pair is the usual cause, so retry from the project root with a fresh pair.
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $retryOut = "$outLog.$stamp"; $retryErr = "$errLog.$stamp"
    $serverPid = [TfWinProc]::Start($SERVER_EXE, (Join-Args $launchArgs), $PSScriptRoot, $retryOut, $retryErr)
    if ($serverPid -ge 0) {
        $outLog = $retryOut; $errLog = $retryErr
        Log "retry from a fresh log pair succeeded (pid $serverPid)"
    } else {
        $werr = [TfWinProc]::LastError
        $tailTxt = ''
        try { if (Test-Path -LiteralPath $errLog) { $tailTxt = ' | ' + $errLog + ' tail: ' + (((Get-Content -LiteralPath $errLog -Tail 5) -join ' / ')) } } catch { }
        Die "could not start $SERVER_EXE (CreateProcess failed: $([ComponentModel.Win32Exception]::new($werr).Message) [Win32 $werr]; cwd $PSScriptRoot; logs $outLog / $errLog" + $tailTxt + ')'
    }
}
[System.IO.File]::WriteAllText($PID_FILE, "$serverPid", (New-Object System.Text.UTF8Encoding($false)))

if ((Setting 'FOREGROUND' '0') -eq '1') {
    # The log is followed in this window; a Ctrl+C on this script stops the server the way start.sh's trap did.
    try {
        $gone = $false
        while (-not $gone) {
            Show-NewLog
            $gone = [TfWinProc]::WaitForExit($serverPid, 1000)
        }
        Show-NewLog
    } finally {
        if (Test-Running) { & (Join-Path $PSScriptRoot 'stop.ps1') -KeepEnv }
    }
$foregroundExit = [TfWinProc]::ExitCode($serverPid)
[TfWinProc]::Forget($serverPid)
exit $foregroundExit
}

Step 4 "Loading: ~$WEIGHTS_GIB GiB of weights, $(Get-DraftsLabel) drafts"

function Get-LoadedGib {
    # A WDDM driver cannot attribute memory to a process, so the pool's total in use is the loading signal instead;
    # this appliance runs one engine, and it owns the unified pool.
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try {
        $used = & nvidia-smi.exe --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
        if ($used -and ([string]$used).Trim() -match '^[0-9]+$') { return ('{0:N1}' -f ([int]([string]$used).Trim() / 1024)) }
    } catch { } finally { $ErrorActionPreference = $old }
    return '0.0'
}

function Fail([string]$Message) {
    Show-NewLog
    Write-Host "`n${D}── last server log lines ──$R"
    $tail = @()
    if (Test-Path -LiteralPath $errLog) { $tail += (Get-Content -LiteralPath $errLog -Tail 40) }
    if (Test-Path -LiteralPath $outLog) { $tail += (Get-Content -LiteralPath $outLog -Tail 40) }
    foreach ($line in ($tail | Select-Object -Last 40)) { Write-Host "  │ $line" }
    Die $Message
}

$start = Get-Date
$nextBeat = 15
$ready = $false
while (-not $ready) {
    $served = Get-ServedName
    if ($served) { $ready = $true; break }
    Show-NewLog
    if (-not (Test-Running)) {
        Fail "the server exited (code $([TfWinProc]::ExitCode($serverPid))) before it was ready"
    }
    $elapsed = [int]((Get-Date) - $start).TotalSeconds
    if ($elapsed -ge $WAIT_TIMEOUT) { Fail "not ready after ${WAIT_TIMEOUT}s; it is still running: see $outLog" }
    $a = Get-AvailableGib
    if ($a -gt 0 -and $a -lt $MEM_FLOOR_GIB) {
        try { Stop-Process -Id $serverPid -Force -ErrorAction SilentlyContinue } catch { }
        Fail "only $a GiB memory left while loading (MEM_FLOOR_GIB $MEM_FLOOR_GIB): stopped"
    }
    if ($elapsed -ge $nextBeat) {
        Write-Host "  ${D}⋯ ${elapsed}s elapsed, $(Get-LoadedGib) GiB on the GPU ($a GiB free)$R"
        $nextBeat += 15
    }
    Start-Sleep -Milliseconds 3000
}
Show-NewLog
$LOADED_S = [int]((Get-Date) - $start).TotalSeconds
Log "Server answered /v1/models after ${LOADED_S}s"

Step 5 "Smoke test: one chat completion"
$SERVED = Get-ServedName
if (-not $SERVED) { $SERVED = $SERVED_NAME }
$body = @{ model = $SERVED; max_tokens = 64; temperature = 0;
        messages = @(@{ role = 'user'; content = 'Reply with OK.' }) } | ConvertTo-Json -Depth 6 -Compress
$reply = ''
# $resp and $msg, never $r or $m: PowerShell variable names are case-insensitive, so a script-scope $r here would
# clobber the $R reset-colour variable set at the top of this file, and the LIVE banner below would then interpolate
# the whole chat-completion object into its text. ($m clobbering $M one line down is the same trap.)
try {
    $resp = Invoke-RestMethod -Uri "$URL/v1/chat/completions" -Method Post -ContentType 'application/json' `
        -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 180 -ErrorAction Stop
    $msg = $resp.choices[0].message
    $text = ''
    foreach ($k in @('content', 'reasoning', 'reasoning_content')) { if ($msg.$k) { $text = ([string]$msg.$k).Trim(); break } }
    if (-not $text) { throw 'empty reply' }
    $reply = ('{0}, {1} tokens' -f ($text.Substring(0, [Math]::Min(40, $text.Length))), $resp.usage.completion_tokens)
} catch {
    Fail "the smoke test request failed; the server is still running"
}
Log "OK: $reply"

# Vision smoke: one real JPEG through --vision, decoded by the engine's picture pipeline over the mounted libjpeg-turbo.
$VISION_RESULT = 'skipped'
if ($VISION -eq '1') {
    $fx = Join-Path $PROJECT_DIR 'third_party\vision-smoke\media_photo.jpg'
    if (Test-Path -LiteralPath $fx) {
        $b64 = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($fx))
        $vbody = @{ model = $SERVED; max_tokens = 48; temperature = 0;
                messages = @(@{ role = 'user'; content = @(
                    @{ type = 'text'; text = 'Answer with exactly one word: what is in this image?' },
                    @{ type = 'image_url'; image_url = @{ url = "data:image/jpeg;base64,$b64" } }) }) } |
            ConvertTo-Json -Depth 8 -Compress
        try {
            $vr = Invoke-RestMethod -Uri "$URL/v1/chat/completions" -Method Post -ContentType 'application/json' `
                -Body ([System.Text.Encoding]::UTF8.GetBytes($vbody)) -TimeoutSec 180 -ErrorAction Stop
            $vm = $vr.choices[0].message
            $vtext = ''
            foreach ($k in @('content', 'reasoning', 'reasoning_content')) { if ($vm.$k) { $vtext = ([string]$vm.$k).Trim(); break } }
            if (-not $vtext) { throw 'empty reply' }
            $VISION_RESULT = 'PASS'
            Log "vision OK: JPEG decoded and answered: '$($vtext.Substring(0, [Math]::Min(40, $vtext.Length)))'"
        } catch {
            $VISION_RESULT = 'FAIL'
            Warn 'vision smoke failed: the image request did not answer; check the codec mount under third_party\optional-libs'
        }
    } else {
        Warn "no JPEG fixture at ${fx}: vision smoke skipped (land the vendored codecs first)"
    }
}

$IP = ''
if ($BIND_HOST -eq '0.0.0.0' -or $BIND_HOST -eq '::') {
    $IP = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notmatch '^127\.' -and $_.IPAddress -notmatch '^169\.254\.' } |
        Sort-Object -Property InterfaceMetric | Select-Object -First 1).IPAddress
} else { $IP = $BIND_HOST }
if (-not $IP) { $IP = '<spark-address>' }
Write-Host "`n$G  ✔ $SERVED is now LIVE! on port $PORT$R`n"
Write-Host @"
    API      http://${IP}:$PORT/v1   (model: $SERVED)
    Loaded   in ${LOADED_S}s · ${avail_gb} GiB was free
    Vision   $VISION_RESULT
    Model    $MODEL_DIR ($QUANT_LABEL)
    Window   $(Get-ArgValue '--context') tokens · $(Get-ArgValue '--parallel') at once · $KV_DTYPE KV · drafts $(Get-DraftsLabel)
    Logs     $outLog
    Restart  .\start.ps1 restart
    Stop     .\stop.ps1
"@

$startLock.Close()
# The success path exits explicitly, like every other terminal path (already-running, DRY_RUN, foreground, Die).
# Without this the script falls off the end and $LASTEXITCODE keeps whatever the last native probe left behind —
# nvidia-smi in Get-AvailableGib / Get-LoadedGib — so a caller that reads the exit code (the menu, or the
# start-mtp.ps1 / start-dflash2.ps1 wrappers) would mistake a successful start for a failure.
exit 0

} finally {
    # Every path lands here — success, the already-running exit 0, a DRY_RUN exit, a foreground exit, a Die, an
    # unexpected error: the shell that ran start.ps1 is handed back exactly as it was found. The launched server
    # keeps the clean environment it inherited at CreateProcess; the calling shell never needed a single variable.
    Restore-TfEnv $tfSnap
    if ($tfPwd) { try { Set-Location -LiteralPath $tfPwd } catch { } }
    $ErrorActionPreference = $tfEap
    try { if ($tfConsole) { [Console]::OutputEncoding = $tfConsole } } catch { }
    if ($startLock) { try { $startLock.Dispose() } catch { } }
}
