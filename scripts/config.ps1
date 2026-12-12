# Shared settings for start.ps1, stop.ps1 and scripts/*.ps1 on Windows 11 ARM64 (Qwen4-35B-FP8, TensorFold's
# flashnext CUDA engine). These scripts serve this project only, and they are pollution-proof in both directions.
# INCOMING — the environment they run in is made clean before anything reads it: every name this recipe owns, the
# TENSORFOLD_*/TF_FLASHNEXT_*/TF_QMMF_* engine variables, and the CUDA-family variables another installation may
# have left (CUDA_*, CUBLAS*, CUBLASLT*, CUPTI*, NCCL*, NVJET_*, TORCH_* — a stray CUDA_VISIBLE_DEVICES alone would
# misdirect the server) are dropped first; then .\.env is loaded as the settings' source of truth. A value left in
# the shell by another project cannot leak into a start, a stop or a build. The escape hatch for a deliberate
# one-off override is TF_KEEP_ENV=1 (in the environment before the call, or in .env), which skips the wipe.
# OUTGOING — start.ps1, stop.ps1 and scripts/prepare.ps1 each snapshot the whole process environment BEFORE
# dot-sourcing this file and hand it back in a finally on every exit path (success, -DryRun/-VisionOnly exit 0,
# Die, unexpected error): the calling shell ends exactly as it began — no recipe variable, no seeded engine
# default, no PATH entry left behind. The launched server keeps the clean environment it inherited at CreateProcess.
# A real stop additionally clears the recipe's names from the shell even if it entered already carrying them.
# The engine builds for this machine: aarch64-windows, sm_121 (GB10 / RTX Spark N1X).
#
# -KeepEnv is for callers that already loaded this file and want their values kept (start.ps1's restart runs
# stop.ps1 -KeepEnv, which dot-sources this file again and skips both the wipe and the extra clear).
param([switch]$KeepEnv)
$ErrorActionPreference = 'Stop'

# ---------------------------------------------------------------------------------------------------------------------
# Helpers, before any setting reads the toolchain.
# ---------------------------------------------------------------------------------------------------------------------

# A setting's value, or a default when the environment does not set it (the Linux scripts' ${NAME:-default}).
function Setting([string]$Name, $Default) {
    $v = [Environment]::GetEnvironmentVariable($Name)
    if ([string]::IsNullOrEmpty($v)) { return $Default }
    return $v
}

function Log([string]$Message) {
    $name = Split-Path -Leaf $MyInvocation.ScriptName
    if (-not $name) { $name = 'tensorfold' }
    if ([Console]::IsOutputRedirected) { Write-Host "[$name] $Message" }
    else { Write-Host "[$name]" -ForegroundColor Cyan -NoNewline; Write-Host " $Message" }
}

function Warn([string]$Message) {
    $name = Split-Path -Leaf $MyInvocation.ScriptName
    if (-not $name) { $name = 'tensorfold' }
    [Console]::Error.WriteLine("[$name] WARN: $Message")
}

function Die([string]$Message) {
    $name = Split-Path -Leaf $MyInvocation.ScriptName
    if (-not $name) { $name = 'tensorfold' }
    [Console]::Error.WriteLine("[$name] ERROR: $Message")
    exit 1
}

# A configured folder can be on a drive that is not present on this machine. Fail early with the fix, not with a
# later "file missing" that looks like a broken download.
function Assert-StoragePath([string]$Name, [string]$Path) {
    if ([string]::IsNullOrWhiteSpace($Path)) { Die "$Name is empty: set $Name in .env in $PROJECT_DIR" }
    $pathRoot = [System.IO.Path]::GetPathRoot($Path)
    if (-not $pathRoot) { Die "$Name=$Path is not an absolute path: set $Name in .env in $PROJECT_DIR to an absolute folder" }
    if (-not (Test-Path -LiteralPath $pathRoot -PathType Container)) {
        Die "$Name=$Path needs drive or share $pathRoot, which is not available. Edit .env in $PROJECT_DIR."
    }
}

# One native command (git, zig, nvcc, cmd), its output streamed, its exit code returned for the caller to judge.
# PowerShell 5.1 turns a native command's stderr into an error record, and with $ErrorActionPreference = 'Stop' that
# record is terminating: zig's build progress (which it prints on stderr) would end the script. This relaxes the
# preference for the one call; the tool's exit code is the contract, not PowerShell's view of its stderr.
function Invoke-Native([string]$Exe, [string[]]$NativeArgs, [switch]$Quiet) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @NativeArgs 2>&1 | ForEach-Object {
            if ($Quiet) { return }
            $line = "$_"
            if (-not $line.Trim()) { return }
            Write-Host "  $line"
        }
    } finally {
        $ErrorActionPreference = $old
    }
    return $LASTEXITCODE
}

# The same call when its output is what is wanted (a version line): its text, both streams merged and trimmed.
function Get-NativeText([string]$Exe, [string[]]$NativeArgs) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $Exe @NativeArgs 2>&1 | ForEach-Object { "$_" }
    } finally {
        $ErrorActionPreference = $old
    }
    return (($out -join "`n").Trim())
}

# The Zig 0.17.0 aarch64-windows build: locate zig on PATH; set ZIG in .env to pin a fixed location.
function Find-Zig {
    $cmd = Get-Command zig.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return 'zig'
}

# The CUDA toolkit's nvcc: CUDA_PATH first, then PATH.
function Find-Nvcc {
    $cudaPath = [Environment]::GetEnvironmentVariable('CUDA_PATH')
    if ($cudaPath) {
        $p = Join-Path $cudaPath 'bin\nvcc.exe'
        if (Test-Path -LiteralPath $p) { return $p }
    }
    $cmd = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return 'nvcc.exe'
}

# vcvarsarm64.bat (native ARM64 tools): nvcc's cl.exe and Zig's MSVC libc and linker. $null when VS has no ARM64
# C++ workload, which prepare.ps1 reports before building.
function Find-Vcvars {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $root = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.ARM64 -property installationPath 2>$null
        if ($root) {
            $candidate = Join-Path $root.Trim() 'VC\Auxiliary\Build\vcvarsarm64.bat'
            if (Test-Path -LiteralPath $candidate) { return $candidate }
        }
        $root = & $vswhere -latest -products * -property installationPath 2>$null
        if ($root) {
            $candidate = Join-Path $root.Trim() 'VC\Auxiliary\Build\vcvarsarm64.bat'
            if (Test-Path -LiteralPath $candidate) { return $candidate }
            $candidate = Join-Path $root.Trim() 'VC\Auxiliary\Build\vcvarsall.bat'
            if (Test-Path -LiteralPath $candidate) { return $candidate }
        }
    }
    return $null
}

# This recipe's directory, whatever the caller's working directory: TensorFold\, .build\ and .state\ live inside it,
# and so does this .env.
$PROJECT_DIR = Split-Path -Parent $PSScriptRoot

# The engine forwards its variables by prefix: config.ps1 sets them, the server inherits them as this shell's child.
$script:TfEnginePattern = '^(TENSORFOLD|TF_FLASHNEXT|TF_QMMF)_[A-Z0-9_]+$'

# Variables this recipe must never inherit from another CUDA / PyTorch installation either. CUDA_VISIBLE_DEVICES
# alone would silently change which GPU the server sees; CUDA_PATH/CUDA_HOME mislead toolchain probes; the rest
# (CUBLAS*, CUPTI*, NCCL*, NVJET_*, TORCH_*) belong to stacks this appliance does not run. These are dropped at
# ENTRY only (build/launch purity): they belong to the machine or to other projects, so the script-exit clear
# leaves them alone (Clear-TfEnvironment -KeepSystemVars) — stop.ps1 clears what this project designed, not the
# NVIDIA installer's variables. Per-file download URLs (VISION_URL_*) are this recipe's own names: wiped on entry
# AND cleared on exit.
$script:TfDangerPattern = '^((CUDA|CUBLAS|CUBLASLT|CUPTI|NCCL|NVJET|TORCH)_[A-Z0-9_]+)$'
$script:TfVisionUrlPattern = '^VISION_URL_[A-Z0-9_]+$'

# Drop every environment variable this recipe owns, so a value left in the shell by another project's script cannot be
# picked up here. It clears the names on this recipe's list, the engine's own prefixes and — unless -KeepSystemVars
# is given — the CUDA-family variables; system variables are never touched, only the dist\native\lib PATH entry this
# file prepends is unwound.
function Clear-TfEnvironment {
    param([switch]$KeepSystemVars)
    $names = @(
        'CONTEXT','DRAFTS','DRY_RUN','DFLASH','DFLASH_DIR','FOREGROUND','HOST','KERNEL_CACHE','KV_DTYPE',
        'LOG_DIR','MAX_TOKENS','MEM_CHECK','MEM_FLOOR_GIB','MEM_NEED_GIB','MEMORY_RESERVE_GIB','MODEL_DIR',
        'MODEL_LABEL','NVCC','PARALLEL','PORT','PYTHON','QUANT_LABEL','SERVED_NAME','SM','STATE_DIR',
        'STOP_TIMEOUT','TEMPERATURE','TF_PREFIX','TF_REF','TF_REPO','TF_SRC','TF_WORK','THINKING','TOP_K','TOP_P',
        'VCVARS','VISION','VISION_CACHE_DIR','VISION_LIBS_DIR','VISION_LIBS_LINEAGE','VISION_LIBS_URL',
        'VISION_MAX_IMAGES','VISION_URLS','WAIT_TIMEOUT','WEIGHTS_GIB','ZIG','ZIG_VERSION',
        'CUDA_CACHE_PATH','TENSORFOLD_MEMORY_RESERVE_GIB','KEEP_LOGS'
    )
    $extra = @()
    try {
        $extra = @(Get-ChildItem Env: -ErrorAction Stop | Where-Object {
            $_.Name -match $script:TfEnginePattern -or $_.Name -match $script:TfVisionUrlPattern -or
            (-not $KeepSystemVars -and $_.Name -match $script:TfDangerPattern)
        } | ForEach-Object { $_.Name })
    } catch {
        # PowerShell's Env: provider is case-insensitive and refuses a block holding both HTTPS_PROXY and https_proxy;
        # cmd.exe reads the same block as it is.
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        try {
            foreach ($line in (& cmd.exe /c set)) {
                $i = ([string]$line).IndexOf('=')
                if ($i -le 0) { continue }
                $n = ([string]$line).Substring(0, $i)
                if ($n -match $script:TfEnginePattern -or $n -match $script:TfVisionUrlPattern -or
                    (-not $KeepSystemVars -and $n -match $script:TfDangerPattern)) { $extra += $n }
            }
        } finally { $ErrorActionPreference = $old }
    }
    foreach ($name in @($names + $extra | Sort-Object -Unique)) {
        if ($name -eq 'TF_KEEP_ENV') { continue }   # the escape hatch is read before the wipe; keep it readable
        Remove-Item -Path "Env:$name" -ErrorAction SilentlyContinue
    }
    # Unwind the lib-dir PATH entries this file prepends (both the environment's TF_PREFIX and the project default,
    # plus the project-owned optional-codec directory).
    $prefixes = @()
    $tfp = [Environment]::GetEnvironmentVariable('TF_PREFIX')
    if ($tfp) { $prefixes += $tfp }
    $prefixes += (Join-Path (Join-Path $PROJECT_DIR 'TensorFold') 'dist')
    foreach ($p in ($prefixes | Sort-Object -Unique)) {
        $lib = (Join-Path $p 'native\lib').TrimEnd('\')
        $parts = @($env:Path -split ';' | Where-Object { $_.TrimEnd('\') -ne $lib })
        $env:Path = ($parts -join ';')
    }
    $vd = [Environment]::GetEnvironmentVariable('VISION_LIBS_DIR')
    if (-not $vd) { $vd = Join-Path $PROJECT_DIR 'third_party\optional-libs' }
    $parts = @($env:Path -split ';' | Where-Object { $_.TrimEnd('\') -ne $vd.TrimEnd('\') })
    $env:Path = ($parts -join ';')
}

# The session setup: wipe first, then read .env as the settings' source of truth. TF_KEEP_ENV=1 skips the wipe.
$keepSession = [bool]$KeepEnv
if (-not $keepSession -and ([Environment]::GetEnvironmentVariable('TF_KEEP_ENV')) -eq '1') { $keepSession = $true }
$envFile = Join-Path $PROJECT_DIR '.env'
# First run: seed .env from the shipped .env.example_windows so there is a real file to edit (MODEL_DIR, toolchain
# paths) instead of a run that dies on empty values. The copy belongs to the user; an existing .env is never
# touched, and a tree without .env.example_windows simply skips the seed.
if (-not (Test-Path -LiteralPath $envFile)) {
    $envExample = Join-Path $PROJECT_DIR '.env.example_windows'
    if (Test-Path -LiteralPath $envExample) {
        try { Copy-Item -LiteralPath $envExample -Destination $envFile -ErrorAction Stop }
        catch { Die "cannot create .env from .env.example_windows: $($_.Exception.Message)" }
        Log 'no .env found: created it from .env.example_windows - edit MODEL_DIR and the toolchain paths before the first run'
    }
}
if (-not $keepSession -and (Test-Path -LiteralPath $envFile)) {
    foreach ($line in (Get-Content -LiteralPath $envFile)) {
        if ($line -match '^\s*(?:export\s+)?TF_KEEP_ENV\s*=\s*"?1"?\s*(#.*)?$') { $keepSession = $true; break }
    }
}
# Per-run operational knobs are honoured across the wipe: they only make sense typed next to a single invocation,
# and none can misdirect the server silently (a stray DRY_RUN just prints the command; a stray MEM_CHECK=0 just
# says so in the log). Everything else — the serving shape (PORT, CONTEXT, VISION, DRAFTS…), paths, the toolchain
# — is honoured from .env only, so a value another project left in the shell can never steer this one. The
# deliberate full-override hatch stays TF_KEEP_ENV=1.
$tfRunKnobs = @('DRY_RUN', 'FOREGROUND', 'MEM_CHECK', 'MEM_NEED_GIB', 'MEM_FLOOR_GIB', 'WAIT_TIMEOUT', 'STOP_TIMEOUT')
$tfIntent = @{}
foreach ($n in $tfRunKnobs) {
    $v = [Environment]::GetEnvironmentVariable($n)
    if ($null -ne $v -and $v -ne '') { $tfIntent[$n] = $v }
}
if (-not $KeepEnv) {
    if ($keepSession) { Log 'TF_KEEP_ENV=1: keeping this shell environment instead of starting clean' }
    else { Clear-TfEnvironment }
}

# .env: KEY=value lines, quotes optional, `#` comments, exported only when the environment does not already set the name.
if (Test-Path -LiteralPath $envFile) {
    foreach ($line in (Get-Content -LiteralPath $envFile)) {
        if ($line -notmatch '^\s*(export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$') { continue }
        $key = $Matches[2]
        $value = $Matches[3]
        if ($value -match '^"([^"]*)"\s*(#.*)?$' -or $value -match "^'([^']*)'\s*(#.*)?$") {
            $value = $Matches[1]
        } else {
            $value = ($value -split '#', 2)[0].TrimEnd()
        }
        if (-not (Test-Path "Env:$key")) { Set-Item -Path "Env:$key" -Value $value }
    }
}

# Re-apply the per-run knobs the caller typed (captured above the wipe), overriding .env for these names only.
if (-not $KeepEnv -and -not $keepSession -and $tfIntent.Count -gt 0) {
    foreach ($n in $tfIntent.Keys) { Set-Item -Path "Env:$n" -Value $tfIntent[$n] }
    Log ('per-run knobs honoured from the caller: ' + (($tfIntent.Keys | Sort-Object | ForEach-Object { "$($_)=$($tfIntent[$_])" }) -join ', '))
}

# ---------------------------------------------------------------------------------------------------------------------
# The checkpoint
# ---------------------------------------------------------------------------------------------------------------------

$MODEL_DIR = Setting 'MODEL_DIR' ''
$MODEL_LABEL = Setting 'MODEL_LABEL' 'Qwen4-35B-FP8'
$QUANT_LABEL = Setting 'QUANT_LABEL' 'FP8, 33 shards, 56.03 GiB'
$WEIGHTS_GIB = [int](Setting 'WEIGHTS_GIB' '57')

# ---------------------------------------------------------------------------------------------------------------------
# The engine and its toolchain
# ---------------------------------------------------------------------------------------------------------------------

# The engine: TensorFold's Zig engine (flashnext CUDA). This project's checkout was imported from the same-model
# Linux recipe's pure tree; its pin is the git commit scripts/prepare.ps1 records in
# windows_patch\snapshots\...\MANIFEST.txt.
$TF_REPO = Setting 'TF_REPO' 'https://github.com/ashhart/TensorFold.git'
$TF_REF = Setting 'TF_REF' ''
$ZIG_VERSION = Setting 'ZIG_VERSION' '0.17.0'
$CUDA_MIN = '13.4'
$ZIG = Setting 'ZIG' (Find-Zig)
$NVCC = Setting 'NVCC' (Find-Nvcc)
$VCVARS = Setting 'VCVARS' (Find-Vcvars)
# The GPU's compute capability, as -Dsm spells it: 121 is this machine (GB10 / RTX Spark N1X).
$SM = Setting 'SM' '121'

# The build tree, all of it inside this project: the TensorFold checkout in TensorFold\, the installed prefix in
# TensorFold\dist\ (native\bin\tensorfold-native.exe, native\lib\*.dll — dist belongs to the user to deploy; the
# scripts never copy, rename or delete what lives there beyond what zig build itself installs), and the build
# scratch (zig-cache, native.out/native.err) in .build\.
$TF_SRC = Setting 'TF_SRC' (Join-Path $PROJECT_DIR 'TensorFold')
$TF_PREFIX = Setting 'TF_PREFIX' (Join-Path $TF_SRC 'dist')
$TF_WORK = Setting 'TF_WORK' (Join-Path $PROJECT_DIR '.build')
$SERVER_EXE = Join-Path $TF_PREFIX 'native\bin\tensorfold-native.exe'
$SERVER_LIB = Join-Path $TF_PREFIX 'native\lib'
# The native ARM64 builds of the optional codecs (libjpeg-turbo 3.1.4.1, the libwebp 1.6.0 decoder, the TensorFold
# grammar library), provisioned under the project by scripts/prepare.ps1 (detect → cache/lineage/download → engine
# gates → deploy → vision-libs.lock.json; -VisionOnly runs just this step). The engine loads these via <exeDir>\..\lib,
# beside the exe, the loader's PATH, and the two codec env vars; this project-owned directory is served through the
# PATH prepend and the env vars below, so TensorFold\dist is never written to.
$VISION_LIBS_DIR = Setting 'VISION_LIBS_DIR' (Join-Path $PROJECT_DIR 'third_party\optional-libs')

# ---------------------------------------------------------------------------------------------------------------------
# The process that replaces the container, and what it serves
# ---------------------------------------------------------------------------------------------------------------------

$CONTAINER_NAME = Setting 'CONTAINER_NAME' 'qwen4-35b-fp8'
$SERVED_NAME = Setting 'SERVED_NAME' 'Qwen4-35B-FP8'
$BIND_HOST = Setting 'HOST' '0.0.0.0'
$PORT = Setting 'PORT' '8888'
$CONTEXT = Setting 'CONTEXT' '524288'
$PARALLEL = Setting 'PARALLEL' '4'
$KV_DTYPE = Setting 'KV_DTYPE' 'fp8'
$MAX_TOKENS = Setting 'MAX_TOKENS' '8192'
$TEMPERATURE = Setting 'TEMPERATURE' '0.6'
$TOP_P = Setting 'TOP_P' '0.95'
$TOP_K = Setting 'TOP_K' '20'
$THINKING = Setting 'THINKING' '1'
# DRAFTS=1 keeps the checkpoint's own MTP drafts (the Linux recipe's default); 0 passes --no-drafts.
$DRAFTS = Setting 'DRAFTS' '1'
# DFLASH=1 serves with the external DFlash2 drafter in DFLASH_DIR (needs the drafter on disk); 0 (default) uses MTP.
$DFLASH = Setting 'DFLASH' '0'
$DFLASH_DIR = Setting 'DFLASH_DIR' ''
$VISION = Setting 'VISION' '1'
$VISION_URLS = Setting 'VISION_URLS' '0'
$VISION_MAX_IMAGES = Setting 'VISION_MAX_IMAGES' '50'

# GB10 unified memory: this deployment runs with a 2 GiB reserve; start.ps1 warns when it is anything else.
$MEMORY_RESERVE_GIB = Setting 'MEMORY_RESERVE_GIB' '2'
if (-not (Test-Path Env:TENSORFOLD_MEMORY_RESERVE_GIB)) { $env:TENSORFOLD_MEMORY_RESERVE_GIB = $MEMORY_RESERVE_GIB }

# The flashnext engine's own variables, the Linux recipe's config.sh defaults. Each one: environment, then .env,
# then the value below — and every TF_FLASHNEXT_*/TF_QMMF_*/TENSORFOLD_* name set here reaches the server process.
$engineDefaults = @(
    @('KV_PAGES',                'TF_FLASHNEXT_KV_PAGES',                '256'),
    @('KV_PAGES_ALL',            'TF_FLASHNEXT_KV_PAGES_ALL',            '0'),
    @('MTP_CONFIDENCE',          'TF_FLASHNEXT_CONFIDENCE',              '-0.35'),
    @('MTP_DRAFTS',              'TF_FLASHNEXT_DRAFTS',                  '6'),
    @('MTP_DRAFTS_GREEDY',       'TF_FLASHNEXT_DRAFTS_GREEDY',           '8'),
    @('GRAPH_TAIL',              'TF_FLASHNEXT_GRAPH_TAIL',              '1'),
    @('DECODE_GRAPH',            'TF_FLASHNEXT_DECODE_GRAPH',            '1'),
    @('WINDOW_GRAPH_PARITY',     'TF_FLASHNEXT_WINDOW_GRAPH_PARITY',     '1'),
    @('GATHER_EARLY',            'TF_FLASHNEXT_GATHER_EARLY',            '1'),
    @('PREFILL_MTP_LEAN',        'TF_FLASHNEXT_PREFILL_MTP_LEAN',        '1'),
    @('GDN_CHAIN_TPR',           'TF_FLASHNEXT_GDN_CHAIN_TPR',           '0'),
    @('WARM_AHEAD',              'TF_FLASHNEXT_WARM_AHEAD',              '1'),
    @('FUSED_SPLIT',             'TF_FLASHNEXT_FUSED_SPLIT',             '1'),
    @('ATTN_LANES',              'TF_FLASHNEXT_ATTN_LANES',              '1'),
    @('DENSE_FP8',               'TF_FLASHNEXT_DENSE_FP8',               '1'),
    @('HC_FP8',                  'TF_FLASHNEXT_HC_FP8',                  '1'),
    @('HEAD_FP8',                'TF_FLASHNEXT_HEAD_FP8',                '1'),
    @('POOLED_FP8',              'TF_FLASHNEXT_POOLED_FP8',              '1'),
    @('MOE_DECODE_FP8',          'TF_FLASHNEXT_MOE_DECODE_FP8',          '1'),
    @('QMMF_HALF_BN',            'TF_QMMF_HALF_BN',                      '1'),
    @('CHUNK',                   'TF_FLASHNEXT_CHUNK',                   '4352'),
    @('PREFILL_SHARE',           'TENSORFOLD_PREFILL_SHARE',             '0.68')
)
foreach ($e in $engineDefaults) {
    if (-not (Test-Path "Env:$($e[1])")) { Set-Item -Path "Env:$($e[1])" -Value (Setting $e[0] $e[2]) }
}

# Memory gates. MEM_NEED_GIB carries the explicit figure this deployment was measured with: 57 GiB of weights, the
# KV pool (TF_FLASHNEXT_KV_PAGES caps it at 256 pages, so it does NOT scale with CONTEXT x PARALLEL), the vision
# tower and the runtime come to ~72 GiB at 524,288/4/fp8 on the 96 GiB unified GB10 — the formula below would
# overestimate that window at ~105 GiB and block a start that in fact loads in ~90 s. Set MEM_NEED_GIB='' to fall
# back to the formula (MEM_NEED_GIB=NN overrides the number); MEM_CHECK=0 starts regardless; the floor stops a load
# that runs the machine dry (and never fires on an unavailable reading).
$MEM_NEED_GIB = Setting 'MEM_NEED_GIB' '72'
$MEM_FLOOR_GIB = [int](Setting 'MEM_FLOOR_GIB' '8')

# Runtime state, archived logs and the JIT/cubin cache all live inside this project; nothing writes into the user profile.
$KERNEL_CACHE = Setting 'KERNEL_CACHE' (Join-Path $TF_WORK 'cache')
$STATE_DIR = Setting 'STATE_DIR' (Join-Path $PROJECT_DIR '.state')
$LOG_DIR = Setting 'LOG_DIR' (Join-Path $STATE_DIR 'logs')
$PID_FILE = Join-Path $STATE_DIR 'server.pid'
$START_LOCK = Join-Path $STATE_DIR 'start.lock'
$WAIT_TIMEOUT = [int](Setting 'WAIT_TIMEOUT' '600')

function Get-KvGib([string]$ContextTokens) {
    $ctx = if ($ContextTokens -and $ContextTokens -match '^[0-9]+$') { $ContextTokens } else { $CONTEXT }
    $per = 32768
    if ($KV_DTYPE -eq 'fp8') { $per = 16896 }
    return [int][math]::Floor(([int64]$per * [int64]$ctx + 1073741823) / 1073741824)
}

function Get-MemNeedGib([string]$ContextTokens) {
    return [int]($WEIGHTS_GIB + [int]$PARALLEL * (Get-KvGib $ContextTokens) + 4 + $MEM_FLOOR_GIB)
}

# Free memory in GiB. On a unified GB10 the host's FreePhysicalMemory is the honest gate for a start; nvidia-smi
# first when it answers (it needs the driver; a sandboxed shell may not reach it).
function Get-AvailableGib {
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try {
        $free = & nvidia-smi.exe --query-gpu=memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1
        if ($free -and ([string]$free).Trim() -match '^[0-9]+$' -and [int]([string]$free).Trim() -gt 0) {
            return [int][math]::Floor([int]([string]$free).Trim() / 1024)
        }
        # A 0 reading is the WDDM/sandbox's "cannot attribute", not an empty machine: it falls through to CIM, and a
        # CIM that is denied returns -1 — the callers treat an unavailable reading as "unknown", never as "no memory".
    } catch { } finally { $ErrorActionPreference = $old }
    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
        return [int][math]::Floor($os.FreePhysicalMemory / 1MB)
    } catch { return -1 }
}

# The names this recipe owns in the server's environment: the engine prefixes plus the explicit serving names.
# start.ps1 logs them (by name; never by value for anything that could be a secret) and the server inherits them.
function Get-ServerEnvironment {
    $explicit = @('MODEL_DIR', 'PARALLEL', 'PORT', 'SERVED_NAME', 'MEMORY_RESERVE_GIB', 'TENSORFOLD_MEMORY_RESERVE_GIB',
        'VISION', 'SM', 'TF_PREFIX', 'TF_WORK', 'CUDA_CACHE_PATH', 'CONTEXT', 'KV_DTYPE')
    $names = @()
    try {
        $names = @(Get-ChildItem Env: -ErrorAction Stop |
            Where-Object { $_.Name -match $script:TfEnginePattern -or $explicit -contains $_.Name } |
            ForEach-Object { $_.Name })
    } catch {
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        try {
            foreach ($line in (& cmd.exe /c set)) {
                $i = ([string]$line).IndexOf('=')
                if ($i -le 0) { continue }
                $n = ([string]$line).Substring(0, $i)
                if ($n -match $script:TfEnginePattern -or $explicit -contains $n) { $names += $n }
            }
        } finally { $ErrorActionPreference = $old }
    }
    return @($names | Sort-Object -Unique)
}

# The JIT/cubin cache, one directory per build so two engines never mix cubins.
if (-not (Test-Path Env:CUDA_CACHE_PATH)) { $env:CUDA_CACHE_PATH = $KERNEL_CACHE }

# The prefix's lib holds the DLLs the Linux loader found through rpath, and the project's third_party\optional-libs
# holds the vendored native ARM64 codecs; Windows' loader searches PATH, so both join PATH in this shell and reach the
# server as its child. Clear-TfEnvironment unwinds exactly these entries.
$visionDirs = @()
foreach ($d in @($SERVER_LIB, $VISION_LIBS_DIR)) {
    if (Test-Path -LiteralPath $d) { $visionDirs += (Get-Item -LiteralPath $d).FullName }
}
foreach ($lib in $visionDirs) {
    if (($env:Path -split ';' -replace '\\+$', '') -notcontains $lib) { $env:Path = "$lib;$env:Path" }
}
# The codec decoders load through the restricted loader; their env vars name the files. The build prefix's lib wins;
# the project-owned directory supplies the files the build does not ship (turbojpeg, webpdecoder, tfgrammar).
foreach ($pair in @(@('TENSORFOLD_LIBTURBOJPEG', 'turbojpeg.dll'), @('TENSORFOLD_LIBWEBP', 'webpdecoder.dll'))) {
    if (Test-Path "Env:$($pair[0])") { continue }
    foreach ($lib in $visionDirs) {
        $dll = Join-Path $lib $pair[1]
        if (Test-Path -LiteralPath $dll) { Set-Item -Path "Env:$($pair[0])" -Value $dll; break }
    }
}
