# Stop the server that .\start.ps1 started, freeing its unified memory. The server gets STOP_TIMEOUT seconds
# (default 30) to shut down; requests still running are cut off (it does not drain them).
# Usage: .\stop.ps1 [-StopTimeout 60]    STOP_TIMEOUT is honoured from the environment; PORT is read from .env
#            (scripts/config.ps1 — the entry wipe drops every other environment variable first).
# The Linux recipe's `docker stop -t 30` became a Ctrl+C to the server's own console: tensorfold-native handles it
# ("Ctrl+C (or closing the console) stops it cleanly"), and a process that has not exited by the timeout is
# terminated, as `docker rm -f` did.
#
# This script serves this project only. A same-named tensorfold-native.exe from another project (another recipe's
# dist\ holds one too) is never stopped by default: processes are owned by this project only when their executable
# path equals $SERVER_EXE. Foreign ones are listed, and stopping them takes an explicit second yes, no default.
# Anti-pollution, both directions (see the header of scripts\config.ps1): the process environment is snapshotted
# before config.ps1 loads and handed back in a finally on every exit path, so the calling shell ends exactly as it
# began; and whatever path a real stop takes, it THEN also clears every environment variable this recipe owns —
# nothing this project designed survives a stop in the shell, not even a value the shell entered carrying.
# (-KeepEnv, used by start.ps1's restart, keeps the caller's settings for its own next launch instead.)
param(
    [switch]$KeepEnv,
    [int]$StopTimeout = 0
)

# ---- environment snapshot -------------------------------------------------------------------------
# See the header: the environment is snapshotted before config.ps1 loads and handed back by the finally at the
# bottom of this file on every exit path. Definitions live above the dot-source so the snapshot predates everything.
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

# Everything from here to the end of this file runs inside this try; the finally returns the shell untouched.
try {

# With -KeepEnv the caller (start.ps1's restart) keeps the settings it already loaded; a real stop clears them.
Set-Location -LiteralPath $PSScriptRoot
. (Join-Path $PSScriptRoot 'scripts\config.ps1') -KeepEnv:$KeepEnv
. (Join-Path $PSScriptRoot 'scripts\winproc.ps1')

# The engine's own path, canonicalised for comparison against a process's; $null when dist\ is not built (then the
# process name is all the ownership test has, and only the pid file the start wrote is believed).
function Get-ServerExeFull {
    try { if (Test-Path -LiteralPath $SERVER_EXE) { return (Get-Item -LiteralPath $SERVER_EXE).FullName } } catch { }
    return $null
}

# Ours when the process carries this project's executable; a same-named one from another path is not. When this
# project's exe is not built ($ExeFull empty) nothing is claimed as ours: an unbuilt project has no server, and
# every running tensorfold-native.exe on the machine belongs to some other recipe.
function Test-OwnServerProcess([System.Diagnostics.Process]$Proc, [string]$ExeFull) {
    $name = [System.IO.Path]::GetFileNameWithoutExtension((Split-Path -Leaf $SERVER_EXE))
    if ($Proc.ProcessName -ne $name) { return $false }
    if (-not $ExeFull) { return $false }
    $p = $null
    try { $p = $Proc.Path } catch { $p = $null }
    if ([string]::IsNullOrEmpty($p)) { return $false }   # path unreadable: never assume, never kill
    return ($p -ieq $ExeFull)
}

# GenerateConsoleCtrlEvent needs the caller attached to the server's console, and attaching means detaching from this
# one first (FreeConsole), which would take the terminal away from the lines this script still has to print. So the
# signal goes through a short-lived PowerShell that has nothing to lose: it attaches, sends, exits. The server runs
# with its own hidden console (scripts/winproc.ps1), so the event reaches it and nothing else. Returns $true when it
# signalled.
function Send-ServerCtrlC([int]$TargetPid) {
    $winproc = Join-Path $PSScriptRoot 'scripts\winproc.ps1'
    $sender = Join-Path $env:TEMP ("tf-ctrlc-" + [guid]::NewGuid().ToString('N') + '.ps1')
    $senderOut = Join-Path $env:TEMP ("tf-ctrlc-" + [guid]::NewGuid().ToString('N') + '.out')
    $senderErr = Join-Path $env:TEMP ("tf-ctrlc-" + [guid]::NewGuid().ToString('N') + '.err')
    $psExe = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    [System.IO.File]::WriteAllText($sender, @"
param([int]`$Target)
. '$winproc'
if ([TfWinProc]::CtrlC(`$Target)) { exit 0 }
exit 2
"@, (New-Object System.Text.UTF8Encoding($false)))
    try {
        $code = [TfWinProc]::Run($psExe, (Join-Args @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                    '-File', $sender, [string]$TargetPid)), $PSScriptRoot, $senderOut, $senderErr)
        return ($code -eq 0)
    } catch { return $false } finally {
        Remove-Item -LiteralPath $sender, $senderOut, $senderErr -Force -ErrorAction SilentlyContinue
    }
}

# Wait for a signalled process to die, then kill it the way `docker rm -f` would; returns when it is gone.
function Wait-ServerExit([int]$Pid_, [int]$GraceSeconds) {
    $deadline = (Get-Date).AddSeconds($GraceSeconds)
    while ((Get-Date) -lt $deadline) {
        if (-not (Get-Process -Id $Pid_ -ErrorAction SilentlyContinue)) { return }
        Start-Sleep -Milliseconds 100
    }
    Log "pid $Pid_ did not exit in ${GraceSeconds}s: terminating it (as docker rm -f did)"
    Stop-Process -Id $Pid_ -Force -ErrorAction SilentlyContinue
    $deadline = (Get-Date).AddSeconds(10)
    while ((Get-Date) -lt $deadline -and (Get-Process -Id $Pid_ -ErrorAction SilentlyContinue)) { Start-Sleep -Milliseconds 100 }
}

function Stop-Server {
    $serverName = [System.IO.Path]::GetFileNameWithoutExtension((Split-Path -Leaf $SERVER_EXE))
    $exeFull = Get-ServerExeFull

    # Current detection: the pid file start.ps1 wrote. It counts only when the process behind it is this project's
    # engine; a record that names a dead pid or another project's process is dropped, never acted on.
    $proc = $null
    if (Test-Path -LiteralPath $PID_FILE) {
        $text = ''
        try { $text = (Get-Content -LiteralPath $PID_FILE -Raw).Trim() } catch { }
        if ($text -match '^[0-9]+$') {
            $candidate = Get-Process -Id ([int]$text) -ErrorAction SilentlyContinue
            if ($candidate) {
                if (Test-OwnServerProcess -Proc $candidate -ExeFull $exeFull) { $proc = $candidate }
                else { Log "the record in $PID_FILE names pid $($candidate.Id), which is not this project's server: dropping the record" }
            }
        }
    }
    if (-not $proc) {
        Remove-Item -LiteralPath $PID_FILE -Force -ErrorAction SilentlyContinue
        # Fallback: a server started outside start.ps1 (or whose record was lost) leaves no pid file. Find the
        # same-named processes and split them by executable path: this project's may be stopped after a yes;
        # another project's is only named, and stopped on a second, separate yes.
        $found = @(Get-Process -Name $serverName -ErrorAction SilentlyContinue)
        $own = @($found | Where-Object { Test-OwnServerProcess -Proc $_ -ExeFull $exeFull })
        $foreign = @($found | Where-Object { -not (Test-OwnServerProcess -Proc $_ -ExeFull $exeFull) })
        if ($own.Count -gt 0) {
            Warn "No live server record in $PID_FILE, but found $($own.Count) running server process(es) of this project:"
            foreach ($o in $own) {
                Write-Host "    pid $($o.Id)   started $($o.StartTime.ToString('yyyy-MM-dd HH:mm:ss'))   $($o.Path)"
            }
            $answer = ''
            try { $answer = Read-Host "Kill these $($own.Count) process(es)? [y/N]" } catch { $answer = '' }
            if ($answer -match '^(y|yes)$') {
                foreach ($o in $own) {
                    Stop-Process -Id $o.Id -Force -ErrorAction SilentlyContinue
                    Log "Killed pid $($o.Id) (force, not a graceful Ctrl+C)"
                }
                Log "stopped; unified memory is being freed"
            } else {
                Log "Left them running; nothing recorded to stop"
            }
        }
        if ($foreign.Count -gt 0) {
            Warn "Found $($foreign.Count) tensorfold-native process(es) that are NOT this project's (different executable path):"
            foreach ($f in $foreign) {
                $fp = 'path not readable'
                try { if ($f.Path) { $fp = $f.Path } } catch { }
                Write-Host "    pid $($f.Id)   started $($f.StartTime.ToString('yyyy-MM-dd HH:mm:ss'))   $fp"
            }
            Log "they belong to another project; this script leaves them alone unless you say yes below"
            $answer = ''
            try { $answer = Read-Host "Stop these foreign $($foreign.Count) process(es) too? [y/N]" } catch { $answer = '' }
            if ($answer -match '^(y|yes)$') {
                foreach ($f in $foreign) {
                    Stop-Process -Id $f.Id -Force -ErrorAction SilentlyContinue
                    Log "stopped foreign pid $($f.Id) (by your choice)"
                }
            } else {
                Log "foreign process(es) left running"
            }
        }
        if ($own.Count -eq 0 -and $foreign.Count -eq 0) { Log "No server recorded in ${PID_FILE}: nothing to stop" }
        return
    }

    $timeout = $StopTimeout
    if ($timeout -le 0) { $timeout = [int](Setting 'STOP_TIMEOUT' '30') }
    Log "Stopping $CONTAINER_NAME (up to ${timeout}s)"
    if (-not (Send-ServerCtrlC $proc.Id)) { Warn "could not send Ctrl+C to pid $($proc.Id); terminating it" }
    Wait-ServerExit $proc.Id $timeout
    Remove-Item -LiteralPath $PID_FILE -Force -ErrorAction SilentlyContinue
    Log "Stopped and removed $CONTAINER_NAME; its unified memory is free again"
}

Stop-Server

} finally {
    # Every path lands here: clean stop, refused kill, foreign-process path, an unexpected error. First the caller's
    # shell goes back to exactly what it was when stop.ps1 was called; then a real stop (not start.ps1's restart,
    # which passes -KeepEnv) additionally clears the recipe's variables from that shell — nothing this project
    # designed survives a stop, not even a value the shell entered already carrying. -KeepSystemVars keeps the
    # machine's own CUDA-family variables (installer's CUDA_PATH, a deliberately set CUDA_VISIBLE_DEVICES): a stop
    # clears what this project designed, never what belongs to the machine. The next start.ps1 then rebuilds
    # everything from .env in a shell that holds none of it.
    Restore-TfEnv $tfSnap
    if ($tfPwd) { try { Set-Location -LiteralPath $tfPwd } catch { } }
    if (-not $KeepEnv -and (Get-Command Clear-TfEnvironment -ErrorAction SilentlyContinue)) {
        Clear-TfEnvironment -KeepSystemVars
        if (Get-Command Log -ErrorAction SilentlyContinue) {
            Log "Cleared this recipe's environment variables (the machine's own variables were left alone); the next start.ps1 reloads them from .env"
        }
    }
}
