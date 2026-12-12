# apply-windows-patches.ps1 — the minimal Windows ARM64 platform patches on this project's TensorFold tree,
# derived from the Inkling precedent (0050) and adapted to the flashnext/DGX tree. Every edit is an anchored,
# exactly-once replacement: an anchor that does not match exactly once is a hard failure, never a guess.
#
#   W1  zig/build/cuda.zig                        the tf-muse tool's POSIX TP session does not exist on Windows;
#                                                 guard its build with if (target.result.os.tag != .windows).
#   W2  zig/src/platform/optional_libraries.zig   libwebp's Windows module is webpdecoder.dll, not the .so soname.
#   W3  zig/src/**.zig                            the diagnostic clocks call std.c.clock_gettime, whose clockid_t is
#                                                 void on Windows; route them through @import("sys") (std.c on Linux,
#                                                 the Win32-backed win_c surface on Windows) — a no-op on Linux.
#
# Nothing here touches runtime inference code: W1 is build glue, W2 a loader name table, W3 diagnostics only.
param(
    [Parameter(Mandatory = $true)][string]$Root,
    [string]$Report = '',
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$records = [System.Collections.Generic.List[string]]::new()
$records.Add("# applied $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')$(if ($DryRun) { ' (DRY RUN)' } else { '' })")

function Edit-Once([string]$Rel, [string]$Old, [string]$New, [string]$Name) {
    $p = Join-Path $Root $Rel
    if (-not (Test-Path -LiteralPath $p)) { throw "$Name : $Rel missing under $Root" }
    $text = [System.IO.File]::ReadAllText($p, [System.Text.Encoding]::UTF8)
    $n = ([regex]::Matches($text, [regex]::Escape($Old))).Count
    if ($n -ne 1) { throw "$Name : anchor in $Rel matched $n time(s), expected exactly 1 — refusing to guess" }
    if (-not $DryRun) {
        [System.IO.File]::WriteAllText($p, $text.Replace($Old, $New), (New-Object System.Text.UTF8Encoding($false)))
    }
    $records.Add("$Name`t$Rel`t1 edit")
    Write-Host "patched $Name : $Rel"
}

# ---- W1: zig/build/cuda.zig — tf-muse is POSIX-TP-only ------------------------------------------
$w1Old = '    @import("muse.zig").tool(b, @import("muse.zig").module(b, target, optimize, cuda, mods.core, mods.lanes), strip); // tf-muse: rank 1 and checks'
$w1New = @(
    '    // tf-muse: rank 1 and checks. Its rank transport is the POSIX TP session (int fds, /dev/shm, RDMA verbs), which',
    '    // Windows does not offer, so the tool is built where that session is: the Windows build installs the server, the',
    '    // CUDA suites and the family tools above, and leaves this one out. The server does not need it.',
    '    if (target.result.os.tag != .windows)',
    '        @import("muse.zig").tool(b, @import("muse.zig").module(b, target, optimize, cuda, mods.core, mods.lanes), strip); // tf-muse: rank 1 and checks'
) -join "`n"
Edit-Once 'zig/build/cuda.zig' $w1Old $w1New 'W1-cuda-zig-muse-guard'

# ---- W2: zig/src/platform/optional_libraries.zig — webp's Windows name ---------------------------
$w2Old = 'item(.webp, "libwebp", if (mac) &.{"libwebpdecoder.3.dylib"} else &.{"libwebpdecoder.so.3"},'
$w2New = 'item(.webp, "libwebp", if (mac) &.{"libwebpdecoder.3.dylib"} else if (win) &.{"webpdecoder.dll"} else &.{"libwebpdecoder.so.3"},'
Edit-Once 'zig/src/platform/optional_libraries.zig' $w2Old $w2New 'W2-optional-libraries-webp-win'

# ---- W3: the diagnostic clocks, std.c -> sys.c everywhere -----------------------------------------
# On Linux sys.c IS std.c, so this is a no-op there; on Windows win_c.zig backs clock_gettime with
# QueryPerformanceCounter and its own timespec/clockid_t, which is the only type the call accepts there.
$srcRoot = Join-Path $Root 'zig\src'
if (-not (Test-Path -LiteralPath $srcRoot)) { throw "W3: no zig\src under $Root" }
$targets = @(Get-ChildItem -LiteralPath $srcRoot -Recurse -Filter '*.zig' |
    Where-Object { Select-String -LiteralPath $_.FullName -Pattern 'std\.c\.clock_gettime' -Quiet })
$w3Files = 0; $w3Hits = 0
foreach ($f in $targets) {
    $text = [System.IO.File]::ReadAllText($f.FullName, [System.Text.Encoding]::UTF8)
    $before = $text
    $c1 = ([regex]'std\.c\.clock_gettime\(').Matches($text).Count
    $text = [regex]::Replace($text, 'std\.c\.clock_gettime\(', '@import("sys").c.clock_gettime(')
    $c2 = ([regex]'std\.c\.CLOCK\.').Matches($text).Count
    $text = [regex]::Replace($text, 'std\.c\.CLOCK\.', '@import("sys").c.CLOCK.')
    $c3 = ([regex]'\bstd\.c\.timespec\b').Matches($text).Count
    $text = [regex]::Replace($text, '\bstd\.c\.timespec\b', '@import("sys").c.timespec')
    if ($text -ne $before) {
        if (-not $DryRun) {
            [System.IO.File]::WriteAllText($f.FullName, $text, (New-Object System.Text.UTF8Encoding($false)))
        }
        $rel = $f.FullName.Substring($Root.Length + 1).Replace('\', '/')
        $records.Add("W3-clock`t$rel`t$($c1 + $c2 + $c3) site(s)")
        $w3Files++; $w3Hits += ($c1 + $c2 + $c3)
        Write-Host "patched W3-clock : $rel ($($c1 + $c2 + $c3) site(s))"
    }
}
$records.Add("W3-clock`tTOTAL`t$w3Files file(s), $w3Hits site(s)")
Write-Host "W3-clock: $w3Files file(s), $w3Hits site(s)"

if ($Report) {
    $dir = Split-Path -Parent $Report
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    [System.IO.File]::WriteAllLines($Report, @($records), (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "record: $Report"
}
Write-Host "WINDOWS-PATCHES-OK files=$($w3Files + 2) edits=$(($records.Count - 1))"
