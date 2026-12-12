# Prepare this RTX Spark to serve Qwen4-35B-A3B-FP8 with TensorFold's Zig engine (tensorfold-native, one GPU):
# provision the pinned vision libraries (the engine's optional codecs), preflight the toolchain (Zig 0.17.0, CUDA
# 13.4 nvcc, the VS ARM64 C++ tools), then build the engine with
#   zig build native -Dsm=121 -Dstrip=true -Dnvcc=... --prefix TensorFold\dist --cache-dir .build\zig-cache
# The build installs TensorFold\dist\native\bin\tensorfold-native.exe; dist belongs to the user to deploy — this
# script only lets zig build write its own artifacts there, and never copies, renames or deletes anything in dist
# itself. The vision libraries land in the project-owned third_party\optional-libs instead.
#
# This script never starts anything: the server is .\start.ps1's job (and the user's to run).
#
# Anti-pollution, both directions (see scripts/config.ps1's header): config.ps1 wipes every recipe, engine and
# CUDA-family variable before .env is read, so a build never inherits another project's environment; and the whole
# process environment is snapshotted before config.ps1 loads and handed back in a finally on every exit path —
# the shell that ran a build ends exactly as it began.
#
# Usage:
#   .\scripts\prepare.ps1              # vision libraries + toolchain preflight + build (warm zig-cache makes it fast)
#   .\scripts\prepare.ps1 -Clean       # drop .build\zig-cache and the logs first (full rebuild)
#   .\scripts\prepare.ps1 -KeepLogs    # archive the previous native.out/.err to .build\logs\ instead of .prev
#   .\scripts\prepare.ps1 -DryRun      # print the resolved settings, the vision plan and the build command; change nothing
#   .\scripts\prepare.ps1 -VisionOnly  # only provision the vision libraries; no toolchain, no build
#   .\scripts\prepare.ps1 -SkipVision  # build only; leave the vision libraries exactly as they are
#   .\scripts\prepare.ps1 -DownloadModel # opt-in: also fetch the checkpoint into MODEL_DIR (adaptive HF / ModelScope)
#
# Vision dependencies. The engine serves images and structured output through three optional native ARM64
# libraries it loads at the first request, each pinned exactly: turbojpeg.dll (libjpeg-turbo 3.1.4.1), webpdecoder.dll
# (libwebp 1.6.0 decoder) and tfgrammar.dll (TensorFold grammar). prepare.ps1 provisions them before building:
#   detect   — deployed file whose SHA256 equals the pin is left untouched; vision-libs.lock.json makes re-runs
#              zero work: no copies, no gates, no network.
#   acquire  — in order: the project codec cache (third_party\.vision-cache, keyed by SHA256 — a file that was
#              downloaded once is never downloaded again), then the local release lineage (VISION_LIBS_LINEAGE),
#              then the network: VISION_URL_<NAME> per file or VISION_LIBS_URL for one mirror zip held in .env.
#              Everything acquired is written into the cache under its SHA256, so every source is persistent.
#   verify   — only bytes that pass the engine's own gates are ever deployed: the pinned SHA256, every export the
#              engine's restricted loaders look up, and the version gate the engine itself enforces (the
#              libjpeg-turbo version string, WebPGetDecoderVersion() == 0x010600).
#   persist  — the deployed set is recorded in third_party\optional-libs\vision-libs.lock.json.
# Downloads need a reachable source: with no cache, no lineage hit and no URL configured the script names the
# missing libraries and how to supply them (VISION=0 in .env opts out of images entirely).
#
# zig reports progress and errors on stderr. The tail printed here is only the last 60 lines; the truth of a build
# is .build\native.err — after every build, grep it for 'error:' (this script does, and fails on a hit).
param(
    [switch]$Clean,
    [switch]$KeepLogs,
    [switch]$DryRun,
    [switch]$VisionOnly,
    [switch]$SkipVision,
    [switch]$DownloadModel
)

$ErrorActionPreference = 'Stop'

# ---- environment snapshot -------------------------------------------------------------------------
# See the header: the environment is snapshotted before config.ps1 loads and handed back by the finally at the
# bottom of this file on every exit path (success, -DryRun/-VisionOnly exit 0, Die, unexpected error). The
# definitions live above the dot-source so the snapshot truly predates everything this recipe owns.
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

# Everything from here to the end of this file runs inside this try; the finally returns the shell untouched.
try {

Set-Location -LiteralPath $PSScriptRoot
. (Join-Path $PSScriptRoot 'config.ps1')
. (Join-Path $PSScriptRoot 'winproc.ps1')

# ---- model weights (opt-in: -DownloadModel) ---------------------------------------------------------
# Off by default: prepare.ps1 never touches the checkpoint unless -DownloadModel is passed, and the step is
# orthogonal to -VisionOnly / -SkipVision. A MODEL_DIR that already holds a matching checkpoint is left alone;
# otherwise the weights are fetched adaptively (Hugging Face / ModelScope by measured latency) into MODEL_DIR,
# resuming any partial file. -DryRun prints the plan and downloads nothing. Success is judged on BOTH the
# downloader's exit code and the checkpoint actually landing on disk, so a stale $LASTEXITCODE cannot fool it.
if ($DownloadModel) {
    if (-not $MODEL_DIR) {
        Die 'MODEL_DIR is empty: set it in .env to say where the weights go, then re-run with -DownloadModel'
    }
    $haveShards = @(Get-ChildItem -LiteralPath $MODEL_DIR -Filter '*.safetensors' -File -ErrorAction SilentlyContinue)
    if ((Test-Path -LiteralPath (Join-Path $MODEL_DIR 'config.json')) -and $haveShards.Count -gt 0) {
        Log "MODEL_DIR already holds a checkpoint ($($haveShards.Count) shard(s)); nothing to download"
    } elseif ($DryRun) {
        Log "DRY_RUN: would download Qwen4-35B-A3B-FP8 into $MODEL_DIR (adaptive HF / ModelScope); nothing was downloaded"
    } else {
        $downloader = Join-Path $PSScriptRoot 'download-model.ps1'
        if (-not (Test-Path -LiteralPath $downloader)) {
            Die 'download-model.ps1 is missing next to prepare.ps1; cannot download the weights'
        }
        Log "MODEL_DIR holds no checkpoint; downloading Qwen4-35B-A3B-FP8 into $MODEL_DIR (adaptive HF / ModelScope)"
        & $downloader -Source auto -TargetDir $MODEL_DIR
        $dlRc = $LASTEXITCODE
        $afterShards = @(Get-ChildItem -LiteralPath $MODEL_DIR -Filter '*.safetensors' -File -ErrorAction SilentlyContinue)
        if ($dlRc -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $MODEL_DIR 'config.json')) -or $afterShards.Count -eq 0) {
            Die "the weight download did not complete (exit $dlRc, $($afterShards.Count) shard(s) on disk); re-run prepare.ps1 -DownloadModel to resume"
        }
        Log "checkpoint ready under $MODEL_DIR ($($afterShards.Count) shard(s))"
    }
}

# ---- vision libraries -------------------------------------------------------------------------------
# The engine's pinned optional codecs. Everything lands in the project-owned $VISION_LIBS_DIR (config.ps1 mounts
# it: the codec env vars name the two decoders, PATH reaches the grammar lib); TensorFold\dist is never written.
$visionCache = Setting 'VISION_CACHE_DIR' (Join-Path $PROJECT_DIR 'third_party\.vision-cache')
$visionRoots = @((Setting 'VISION_LIBS_LINEAGE' '') -split ';' |
    ForEach-Object { $_.Trim() } | Where-Object { $_ -and (Test-Path -LiteralPath $_) })
$visionPins = [ordered]@{
    'turbojpeg.dll'   = @{
        sha     = 'BBA2218767704B7CFC4647754448A70EC08A7CDC959D64901CAB3FD5DE70AFE2'
        vision  = $true
        exports = @('tj3Init', 'tj3Destroy', 'tj3Set', 'tj3Get', 'tj3DecompressHeader', 'tj3Decompress8', 'tj3GetErrorCode')
        gate    = 'string'
        gateArg = 'libjpeg-turbo version 3\.1\.4\.1'
    }
    'webpdecoder.dll' = @{
        sha     = 'E352FF994D1387F4F666D5F6F11F3EFA94DA7CF82A7192FEC110092028CCE95C'
        vision  = $true
        exports = @('WebPGetDecoderVersion', 'WebPGetInfo', 'WebPDecodeRGBAInto')
        gate    = 'webpversion'
        gateArg = '0x010600'
    }
    'tfgrammar.dll'   = @{
        sha     = '760B3D71E1C1C5CC01F443992AC68343BDFCC37D33CF5197D7C1364492B4B9EE'
        vision  = $false
        exports = @('tfg_open', 'tfg_close', 'tfg_words', 'tfg_compile', 'tfg_free', 'tfg_matcher', 'tfg_matcher_free',
                    'tfg_accept', 'tfg_rollback', 'tfg_terminated', 'tfg_fill', 'tfg_drafts')
        gate    = 'exports'
        gateArg = ''
    }
}
$visionLock = Join-Path $VISION_LIBS_DIR 'vision-libs.lock.json'

function Get-Sha256File([string]$Path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash }

function Test-VisionPinned([string]$Path, [hashtable]$Pin) {
    (Test-Path -LiteralPath $Path) -and ((Get-Sha256File $Path) -eq $Pin.sha)
}

# The engine's own gates, run over a file about to be deployed (core/picture/jpeg.zig byte-scans the libjpeg-turbo
# version string; core/picture/webp.zig calls WebPGetDecoderVersion(); the restricted loaders look up each export).
function Install-VisionGates([string]$Path, [hashtable]$Pin) {
    if (-not ('TfLoad' -as [type])) {
        Add-Type -Language CSharp -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class TfLoad {
  [DllImport("kernel32", SetLastError=true, CharSet=CharSet.Unicode)] static extern IntPtr LoadLibraryW(string f);
  [DllImport("kernel32", SetLastError=true)] static extern IntPtr GetProcAddress(IntPtr m, string n);
  [DllImport("kernel32", SetLastError=true)] static extern bool FreeLibrary(IntPtr m);
  public static IntPtr Open(string f){ return LoadLibraryW(f); }
  public static bool Has(IntPtr m, string n){ return GetProcAddress(m,n) != IntPtr.Zero; }
  public static void Close(IntPtr m){ FreeLibrary(m); }
}
'@
    }
    if ($Pin.gate -eq 'webpversion' -and -not ('TfWebp' -as [type])) {
        Add-Type -Language CSharp -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class TfWebp {
  [DllImport("kernel32", SetLastError=true, CharSet=CharSet.Unicode)] static extern IntPtr LoadLibraryW(string f);
  [DllImport("kernel32", SetLastError=true)] static extern IntPtr GetProcAddress(IntPtr m, string n);
  [UnmanagedFunctionPointer(CallingConvention.Cdecl)] public delegate int WebPGetDecoderVersion();
  public static int Version(string file) {
    IntPtr m = LoadLibraryW(file);
    if (m == IntPtr.Zero) { throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error()); }
    IntPtr a = GetProcAddress(m, "WebPGetDecoderVersion");
    if (a == IntPtr.Zero) { throw new Exception("WebPGetDecoderVersion missing"); }
    return Marshal.GetDelegateForFunctionPointer<WebPGetDecoderVersion>(a)();
  }
}
'@
    }
    if ($Pin.gate -eq 'string') {
        $txt = [System.Text.Encoding]::GetEncoding('ISO-8859-1').GetString([System.IO.File]::ReadAllBytes($Path))
        if ($txt -notmatch $Pin.gateArg) { Die "$([IO.Path]::GetFileName($Path)) is not the pinned build: version string gate failed" }
    }
    $m = [TfLoad]::Open($Path)
    if ($m -eq [IntPtr]::Zero) { Die "could not load $Path for the export check (LoadLibrary failed)" }
    try {
        foreach ($e in $Pin.exports) {
            if (-not [TfLoad]::Has($m, $e)) { Die "$([IO.Path]::GetFileName($Path)) lacks the export $e the engine looks up" }
        }
    } finally { [void][TfLoad]::Close($m) }
    if ($Pin.gate -eq 'webpversion') {
        $v = [TfWebp]::Version($Path)
        if ($v -ne 0x010600) { Die "webpdecoder.dll reports WebPGetDecoderVersion 0x{0:X6}, the engine refuses anything but 0x010600" -f $v }
    }
}

# A resolved source for one library: an already-cached file, or one found in the local release lineage.
function Find-VisionSource([string]$Name, [hashtable]$Pin) {
    $cached = Join-Path $visionCache ($Pin.sha + '--' + $Name)
    if ((Test-Path -LiteralPath $cached) -and ((Get-Sha256File $cached) -eq $Pin.sha)) {
        return @{ path = $cached; source = 'cache' }
    }
    $base = [IO.Path]::GetFileNameWithoutExtension($Name)
    foreach ($root in $visionRoots) {
        foreach ($cand in @((Join-Path $root $Name), (Join-Path $root ('lib' + $base + '.dll')))) {
            if ((Test-Path -LiteralPath $cand) -and ((Get-Sha256File $cand) -eq $Pin.sha)) {
                return @{ path = $cand; source = "lineage:$root" }
            }
        }
    }
    return $null
}

# The network step: VISION_URL_<NAME> per file, else every missing name out of one VISION_LIBS_URL mirror zip.
# Whatever downloads passes the pin and is written into the cache — the next run finds it there and never re-downloads.
$script:visionZipDir = $null
function Get-VisionDownload([string]$Name, [hashtable]$Pin) {
    $base = [IO.Path]::GetFileNameWithoutExtension($Name).ToUpperInvariant()
    New-Item -ItemType Directory -Force -Path $visionCache | Out-Null
    $url = (Setting ("VISION_URL_" + $base) '')
    if ($url) {
        $tmp = Join-Path $env:TEMP ($Name + '.' + [Guid]::NewGuid().ToString('N').Substring(0, 8) + '.part')
        try {
            Log "  download $Name from $url"
            Invoke-WebRequest -Uri $url -OutFile $tmp -TimeoutSec 600 -UseBasicParsing
            if ((Get-Sha256File $tmp) -ne $Pin.sha) { Die "downloaded $Name does not match the pinned SHA256: refusing it" }
            $cached = Join-Path $visionCache ($Pin.sha + '--' + $Name)
            Copy-Item -LiteralPath $tmp -Destination $cached -Force
            return @{ path = $cached; source = "url:$url" }
        } finally { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
    }
    $zip = (Setting 'VISION_LIBS_URL' '')
    if (-not $zip) { return $null }
    if (-not $script:visionZipDir) {
        # Cache key for the mirror zip: a short SHA256 of the URL text, so a changed URL re-downloads cleanly and
        # the same URL is only ever fetched once (Get-Sha256File reads files, so the URL string is hashed directly).
        $key = [BitConverter]::ToString((([System.Security.Cryptography.SHA256]::Create()).ComputeHash([Text.Encoding]::UTF8.GetBytes($zip)))).Replace('-', '').Substring(0, 16)
        $zipFile = Join-Path $visionCache ('mirror-' + $key + '.zip')
        if (-not (Test-Path -LiteralPath $zipFile)) {
            Log "  download mirror zip from $zip"
            Invoke-WebRequest -Uri $zip -OutFile $zipFile -TimeoutSec 600 -UseBasicParsing
        }
        $script:visionZipDir = Join-Path $visionCache ('mirror-' + $key)
        if (-not (Test-Path -LiteralPath $script:visionZipDir)) {
            Expand-Archive -LiteralPath $zipFile -DestinationPath $script:visionZipDir -Force
        }
    }
    foreach ($f in @(Get-ChildItem -LiteralPath $script:visionZipDir -Recurse -File)) {
        if ((Test-VisionPinned $f.FullName $Pin)) {
            $cached = Join-Path $visionCache ($Pin.sha + '--' + $Name)
            Copy-Item -LiteralPath $f.FullName -Destination $cached -Force
            return @{ path = $cached; source = "zip:$zip" }
        }
    }
    return $null
}

function Invoke-VisionProvision {
    Log 'vision libraries: pinned ARM64 codecs (turbojpeg 3.1.4.1, webpdecoder 1.6.0, tfgrammar)'
    $plan = @()
    foreach ($name in $visionPins.Keys) {
        $pin = $visionPins[$name]
        $dst = Join-Path $VISION_LIBS_DIR $name
        if (Test-VisionPinned $dst $pin) {
            $plan += @{ name = $name; state = 'deployed'; bytes = (Get-Item -LiteralPath $dst).Length }
            continue
        }
        $found = Find-VisionSource $name $pin
        if (-not $found) { $found = Get-VisionDownload $name $pin }
        if ($found) { $plan += @{ name = $name; state = 'install'; src = $found.path; from = $found.source } }
        else { $plan += @{ name = $name; state = 'missing' } }
    }

    if ($DryRun) {
        foreach ($p in $plan) {
            $more = if ($p.state -eq 'deployed') { " ($($p.bytes) B)" } elseif ($p.state -eq 'install') { " from $($p.from)" } else { '' }
            Log ('  [dry-run] {0,-16} {1}{2}' -f $p.name, $p.state, $more)
        }
        return
    }

    New-Item -ItemType Directory -Force -Path $VISION_LIBS_DIR, $visionCache | Out-Null
    $failed = @()
    foreach ($p in $plan) {
        $name = $p.name
        if ($p.state -eq 'deployed') { Log ('  {0,-16} deployed, pinned' -f $name); continue }
        if ($p.state -eq 'missing') {
            if ($visionPins[$name].vision -and ($VISION -eq '1')) { $failed += $name }
            else { Warn "  $($name) unavailable (structured output degrades to HTTP 400s without it)" }
            continue
        }
        $dst = Join-Path $VISION_LIBS_DIR $name
        $tmp = "$dst.$([Guid]::NewGuid().ToString('N').Substring(0, 8)).part"
        try {
            Copy-Item -LiteralPath $p.src -Destination $tmp -Force
            Install-VisionGates $tmp $visionPins[$name]
            Move-Item -LiteralPath $tmp -Destination $dst -Force
            Log ('  {0,-16} landed from {1} (sha256, exports, version gate OK)' -f $name, $p.from)
        } finally { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
    }

    # Persist: the lock records the deployed set; the next run reads it and does nothing at all.
    $lock = [ordered]@{ created = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'); libs = [ordered]@{} }
    foreach ($name in $visionPins.Keys) {
        $dst = Join-Path $VISION_LIBS_DIR $name
        if (Test-VisionPinned $dst $visionPins[$name]) {
            $lock.libs[$name] = @{ sha256 = $visionPins[$name].sha; bytes = (Get-Item -LiteralPath $dst).Length }
        }
    }
    if ($lock.libs.Count -gt 0) {
        $text = $lock | ConvertTo-Json -Depth 4
        if (-not (Test-Path -LiteralPath $visionLock) -or ((Get-Content -LiteralPath $visionLock -Raw) -ne $text)) {
            [System.IO.File]::WriteAllText($visionLock, $text, (New-Object System.Text.UTF8Encoding($false)))
        }
    }

    if ($failed.Count -gt 0) {
        Die ("vision libraries missing with no source: {0} — put them in {1}, scan VISION_LIBS_LINEAGE, set VISION_URL_<NAME>/VISION_LIBS_URL in .env, or VISION=0 to serve text only" -f ($failed -join ', '), $visionCache)
    }

    # The JPEG the start.ps1 vision smoke posts: the engine tree's own inkling2 fixture, mirrored into the project
    # so the smoke works from the project alone. Only reached once the codec set is complete.
    $fxSrc = Join-Path $TF_SRC 'zig\src\families\inkling2\fixtures\media_photo.jpg'
    if (Test-Path -LiteralPath $fxSrc) {
        $fxDir = Join-Path $PROJECT_DIR 'third_party\vision-smoke'
        $fxDst = Join-Path $fxDir 'media_photo.jpg'
        if (-not (Test-Path -LiteralPath $fxDst) -or ((Get-Sha256File $fxSrc) -ne (Get-Sha256File $fxDst))) {
            New-Item -ItemType Directory -Force -Path $fxDir | Out-Null
            Copy-Item -LiteralPath $fxSrc -Destination $fxDst -Force
            Log "  vision smoke fixture: $fxDst"
        }
    } else {
        Warn "no media_photo.jpg under ${TF_SRC}: the start.ps1 vision smoke will skip until one lands in third_party\vision-smoke"
    }

    Log 'vision libraries: complete set in place (lock: vision-libs.lock.json)'
}

if ($VisionOnly) { Invoke-VisionProvision; exit 0 }

New-Item -ItemType Directory -Force -Path $TF_WORK | Out-Null
$nativeOut = Join-Path $TF_WORK 'native.out'
$nativeErr = Join-Path $TF_WORK 'native.err'
$buildCmd = Join-Path $TF_WORK 'build.cmd'

# The authoritative build command, as scripts/prepare.ps1 has always wrapped it (build-smoke.md).
$zigArgs = [System.Collections.Generic.List[string]]::new()
$zigArgs.Add('build')
$zigArgs.Add('native')
$zigArgs.Add("-Dsm=$SM")
if ((Setting 'NATIVE_FP_DECODE' '') -ne '') { $zigArgs.Add("-Dnative-fp-decode=$(Setting 'NATIVE_FP_DECODE' '1')") }
$zigArgs.Add('-Dstrip=true')
$zigArgs.Add("-Dnvcc=$NVCC")
$zigArgs.Add('--prefix'); $zigArgs.Add($TF_PREFIX)
$zigArgs.Add('--cache-dir'); $zigArgs.Add((Join-Path $TF_WORK 'zig-cache'))
$zigArgs.Add('--summary'); $zigArgs.Add('all')

# The batch that carries the command: vcvarsarm64 first (nvcc drives cl.exe for the host half; Zig links against the
# MSVC ARM64 tools), then zig with both streams redirected to the files the discipline reads afterwards.
$batchLines = @('@echo off')
if ($VCVARS -and (Test-Path -LiteralPath $VCVARS)) {
    $batchLines += "call `"$VCVARS`" >nul 2>&1"
    $batchLines += 'if errorlevel 1 exit /b 91'
}
$zigLine = '"' + $ZIG + '" ' + (Join-Args $zigArgs.ToArray())
$batchLines += "$zigLine 1>`"$nativeOut`" 2>`"$nativeErr`""
$batchLines += 'exit /b %ERRORLEVEL%'

if ($DryRun) {
    Log "TF_SRC    = $TF_SRC"
    Log "TF_PREFIX = $TF_PREFIX   (dist belongs to the user; zig build installs into it)"
    Log "TF_WORK   = $TF_WORK"
    Log "ZIG       = $ZIG"
    Log "NVCC      = $NVCC"
    Log "VCVARS    = $(if ($VCVARS) { $VCVARS } else { '(not found — the build will refuse)' })"
    Log "SM        = $SM"
    Invoke-VisionProvision
    Log 'build command:'
    foreach ($l in $batchLines) { Write-Host "  $l" }
    exit 0
}

# ---- preflight -------------------------------------------------------------------------------
Log 'preflight: source tree'
if (-not (Test-Path -LiteralPath (Join-Path $TF_SRC 'build.zig'))) {
    Die "no TensorFold checkout in $TF_SRC (build.zig missing)"
}
$zigVersionFile = Join-Path $TF_SRC '.zig-version'
if (-not (Test-Path -LiteralPath $zigVersionFile)) { Die "no .zig-version in $TF_SRC" }
$wantZig = (Get-Content -LiteralPath $zigVersionFile -Raw).Trim()
if ($wantZig -ne $ZIG_VERSION) { Die "TensorFold\.zig-version is $wantZig, .env wants Zig ${ZIG_VERSION}: they must agree" }

Log 'preflight: zig'
if (-not (Test-Path -LiteralPath $ZIG)) { Die "zig not found: $ZIG (set ZIG in .env)" }
$zigText = Get-NativeText $ZIG @('version')
if ($zigText -ne $ZIG_VERSION) { Die "zig reports '$zigText', expected exactly $ZIG_VERSION" }
Log "  zig $zigText OK"

Log 'preflight: nvcc'
if (-not (Test-Path -LiteralPath $NVCC)) { Die "nvcc not found: $NVCC (set NVCC in .env)" }
$nvccText = Get-NativeText $NVCC @('--version')
if ($nvccText -notmatch "release $CUDA_MIN") { Die "nvcc is not release $CUDA_MIN :`n$nvccText" }
Log "  nvcc release $CUDA_MIN OK"

Log 'preflight: MSVC ARM64'
if (-not $VCVARS -or -not (Test-Path -LiteralPath $VCVARS)) {
    Die 'vcvarsarm64.bat not found: install the VS 2022 Build Tools with the VC\...\ARM64 C++ workload, or set VCVARS in .env'
}
$clCmd = Join-Path $TF_WORK 'cl-check.cmd'
[System.IO.File]::WriteAllLines($clCmd, @(
    '@echo off',
    "call `"$VCVARS`" >nul 2>&1",
    'if errorlevel 1 exit /b 91',
    'where cl.exe',
    'exit /b %ERRORLEVEL%'
), (New-Object System.Text.ASCIIEncoding))
$clOutFile = Join-Path $TF_WORK 'cl-check.out'
$clErrFile = Join-Path $TF_WORK 'cl-check.err'
$code = [TfWinProc]::Run($env:ComSpec, "/c `"$clCmd`"", $TF_WORK, $clOutFile, $clErrFile)
$clLine = if (Test-Path -LiteralPath $clOutFile) { (Get-Content -LiteralPath $clOutFile -Raw) } else { '' }
if ($code -ne 0 -or $clLine -notmatch 'cl\.exe') {
    Die "cl.exe is not on PATH after importing $VCVARS (exit $code): install the VS ARM64 C++ workload"
}
Log ("  cl.exe: " + ($clLine -split "`r?`n" | Where-Object { $_ } | Select-Object -First 1))

Log 'preflight: disk and memory headroom'
$driveRoot = [System.IO.Path]::GetPathRoot($TF_WORK)
$freeGiB = 0
try {
    $psDrive = Get-PSDrive -Name ($driveRoot.TrimEnd('\', ':')) -ErrorAction Stop
    $freeGiB = [int][math]::Floor($psDrive.Free / 1GB)
} catch { }
if ($freeGiB -gt 0 -and $freeGiB -lt 40) { Warn "only $freeGiB GiB free on ${driveRoot} (a full build wants 40+)" }
if ($freeGiB -gt 0 -and $freeGiB -lt 20) { Die "only $freeGiB GiB free on ${driveRoot}: too tight to build" }
$avail = Get-AvailableGib
if ($avail -gt 0) {
    $need = if ($MEM_NEED_GIB) { $MEM_NEED_GIB } else { Get-MemNeedGib $CONTEXT }
    Log "  $avail GiB memory free now (a start needs ~$need; start.ps1 gates it)"
} else {
    Log '  memory reading unavailable here (nvidia-smi/CIM silent); start.ps1 skips its gate on such a reading'
}

# ---- vision libraries -------------------------------------------------------------------------------
# Provisioned before the build: an image-capable build that starts to a refused JPEG is a broken deployment, and the
# provisioning is offline-fast when the lock and cache are satisfied.
if ($SkipVision) { Log 'vision libraries: skipped (-SkipVision)' } else { Invoke-VisionProvision }

# ---- clean / rotate ----------------------------------------------------------------------------
if ($Clean) {
    Log 'clean: dropping .build\zig-cache and the build logs'
    Remove-Item -LiteralPath (Join-Path $TF_WORK 'zig-cache') -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $nativeOut, $nativeErr -Force -ErrorAction SilentlyContinue
}
if ($KeepLogs) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $archive = Join-Path $TF_WORK 'logs'
    New-Item -ItemType Directory -Force -Path $archive | Out-Null
    foreach ($f in @($nativeOut, $nativeErr)) {
        if (Test-Path -LiteralPath $f) {
            Copy-Item -LiteralPath $f -Destination (Join-Path $archive ((Split-Path -Leaf $f) + '.' + $stamp)) -Force
        }
    }
}
foreach ($f in @($nativeOut, $nativeErr)) {
    if (Test-Path -LiteralPath $f) { Move-Item -LiteralPath $f -Force ($f + '.prev') -ErrorAction SilentlyContinue }
}

# ---- build -------------------------------------------------------------------------------------
[System.IO.File]::WriteAllLines($buildCmd, $batchLines, (New-Object System.Text.ASCIIEncoding))
Log "build: zig build native -Dsm=$SM -Dstrip=true -Dnvcc=... (this can take a while on a cold cache)"
$buildStart = Get-Date
$code = [TfWinProc]::Run($env:ComSpec, "/c `"$buildCmd`"", $TF_SRC, (Join-Path $TF_WORK 'console.out'), (Join-Path $TF_WORK 'console.err'))
$elapsed = [int]((Get-Date) - $buildStart).TotalSeconds
Log "build: zig exited with code $code after ${elapsed}s"

# ---- the native.err discipline -------------------------------------------------------------------
$bad = @()
if (Test-Path -LiteralPath $nativeErr) {
    $bad = @(Select-String -Path $nativeErr -Pattern 'error:' -ErrorAction SilentlyContinue |
        Where-Object { $_.Line -notmatch 'the following build command' })
} else {
    Warn "no $nativeErr — zig produced nothing"
}

Log ("native.err: {0} 'error:' line(s) (excluding the build-command banner)" -f $bad.Count)
foreach ($b in ($bad | Select-Object -First 40)) { [Console]::Error.WriteLine('  ' + $b.Line) }

$tail = @()
if (Test-Path -LiteralPath $nativeErr) { $tail = @(Get-Content -LiteralPath $nativeErr -Tail 60 -ErrorAction SilentlyContinue) }
Write-Host ''
Write-Host '---- last lines of native.err ----'
foreach ($line in $tail) { Write-Host "  $line" }
Write-Host '----------------------------------'

if ($code -ne 0) { Die "zig build failed (exit $code): full log in $nativeErr" }
if ($bad.Count -gt 0) { Die "zig wrote $($bad.Count) 'error:' line(s) to native.err despite exiting 0: full log in $nativeErr" }
if (-not (Test-Path -LiteralPath $SERVER_EXE)) { Die "build reported success but $SERVER_EXE is missing" }

# A record of what this prefix was built from (the manifest's companion).
$gitHead = ''
$old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
try { $gitHead = (git -C $TF_SRC rev-parse HEAD 2>$null) } catch { } finally { $ErrorActionPreference = $old }
$info = @(
    "built=$([DateTime]::Now.ToString('yyyy-MM-dd HH:mm:ss'))",
    "seconds=$elapsed",
    "zig=$zigText",
    "nvcc=$(($nvccText -split "`n" | Select-Object -Last 1))",
    "tf_src=$TF_SRC",
    "git_head=$($gitHead.Trim())",
    "exe=$SERVER_EXE",
    "exe_bytes=$((Get-Item -LiteralPath $SERVER_EXE).Length)"
)
[System.IO.File]::WriteAllLines((Join-Path $TF_WORK 'build-info.txt'), $info, (New-Object System.Text.UTF8Encoding($false)))

Log "BUILD-OK: $SERVER_EXE ($((Get-Item -LiteralPath $SERVER_EXE).Length) bytes, native.err clean)"
Log 'Next: the user runs .\start.ps1 (build artifacts deploy under the user, never by this script).'
exit 0

} finally {
    # Every path lands here (also the -VisionOnly / -DryRun exit 0 above and any Die): the shell that ran the build
    # is handed back exactly as it was found — environment, working directory and all. See the header.
    Restore-TfEnv $tfSnap
    if ($tfPwd) { try { Set-Location -LiteralPath $tfPwd } catch { } }
    $ErrorActionPreference = $tfEap
}
