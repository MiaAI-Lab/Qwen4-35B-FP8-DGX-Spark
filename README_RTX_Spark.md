# Qwen4-35B-FP8 on Windows 11 ARM64 — native TensorFold engine


**TL;DR — from the release archive, no build toolchain needed**

1. Download the [release archive](https://github.com/edisonchan/Qwen4-35B-FP8-RTX-Spark/releases/tag/v2026.12.12)
   and unzip it **outside** `Program Files` (the engine writes `logs\` and `.state\` next to itself).
2. Double-click `menu.bat` (first run creates `.env` from `.env.example_windows` for you). No weights yet?
   Press **4** — it asks where the weights should go (default from `.env`), measures latency and
   picks Hugging Face or ModelScope for you. Already have them? Press **4** and point it at the
   folder; the choice is saved to `.env` so **1** finds it.
3. Press **1**. When it reports the server is ready, the API answers on `http://127.0.0.1:8888/v1`.

Building from source instead? [Build from source](#build-from-source) · Long version, potholes
included: [Quick start from the release archive](#quick-start-from-the-release-archive).

---

Native Windows ARM64 build of the TensorFold (`flashnext`) lane for **`Qwen/Qwen4-35B-A3B-FP8`**.
No Docker, no WSL, no Linux container: a single `tensorfold-native.exe` compiled for `sm_121`,
reading the safetensors checkpoint straight from a local directory.

- **One process, one port.** OpenAI-compatible API on `http://127.0.0.1:8888/v1`.
- **4 concurrent streams** at a 524288-token window, fp8 KV cache (verified; more is untested).
- **Load in ~92 s** on this appliance; built-in MTP speculative drafts (`DRAFTS=1`).
- **Vision** enabled (`--vision`, up to 50 images) through native ARM64 codec DLLs.
- **Rebuildable**: the engine comes from the vendored `TensorFold/` tree plus three anchored
  platform patches and the `prepare.ps1` build script.

The upstream Linux/Docker recipe is kept unchanged in the root
[README.md](README.md); this guide only adds the Windows side.

This is a port of [`MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark`](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark)
(Apache-2.0, © 2026 MiaAI-Lab), forked to
[`edisonchan/Qwen4-35B-FP8-RTX-Spark`](https://github.com/edisonchan/Qwen4-35B-FP8-RTX-Spark), and
built on the TensorFold engine by Ash Hart. All upstream authors are credited in
[`NOTICE`](NOTICE) — the model, the engine and the recipe are their work, not this fork's.

---

## Requirements

| | |
|---|---|
| OS | Windows 11 ARM64 |
| GPU | NVIDIA GB10 class (`sm_121`) — RTX Spark / DGX Spark; driver with CUDA 13.x; memory is shared with the host |
| Host RAM | unified memory; this deployment was verified with a ~72 GiB working set at start (`MEM_NEED_GIB=72`) |
| Shell | PowerShell 5.1 or 7 (`powershell.exe` is enough) |
| Disk | ~56 GiB checkpoint + ~200 MiB runtime + build scratch |
| Optional (source build) | Zig 0.17.0 (aarch64-windows), VS2022 Build Tools with ARM64 tools, CUDA 13.4 toolkit (`nvcc`), git |

Nothing is installed by these scripts.

## Quick start from the release archive

The release archive — **[v2026.12.12](https://github.com/edisonchan/Qwen4-35B-FP8-RTX-Spark/releases/tag/v2026.12.12)** —
is a ready-to-run folder: `tensorfold-native.exe` (Windows ARM64), the vision DLLs, the scripts, and
the docs. No Zig, no CUDA toolkit, no Visual Studio — only the driver.

1. Unzip the archive anywhere **outside** `Program Files` (the engine writes `logs\` and `.state\`
   next to itself and needs write access to its own folder).
2. Double-click `menu.bat`. It runs under PowerShell 5.1 and 7:
   - **1** start the server — asks MTP / DFlash2 / follow `.env`; **2** stop; **3** restart (same question);
   - **4** download the weights — asks where they should go (default from `.env`), auto-detects
     Hugging Face / ModelScope by latency, resumes on re-run; **5** status (engine / weights / server / API).
3. The menu returns to the prompt once the server reports ready (~90–100 s on this hardware).

Prefer the command line? The same actions are:

```powershell
.\scripts\download-model.ps1 -Source auto -TargetDir D:\models\Qwen4-35B-A3B-FP8  # weights, once
.\start.ps1                      # start; follows .env; leaves an already-running server alone
.\start.ps1 restart              # restart with the current .env settings
.\start-mtp.ps1                  # same, forcing the built-in MTP drafts for this one call
.\start-dflash2.ps1              # same, forcing the external DFlash2 drafter for this one call
.\stop.ps1                       # stop
```

Weights come from menu option **4**, or see [Getting the weights](#getting-the-weights) below.

## Build from source

Only needed to produce the engine yourself — the release archive already contains it. This path
requires the toolchain from [Requirements](#requirements).

1. `.env` is created from `.env.example_windows` on first run (by the menu or any script); edit it and set
   the checkpoint and toolchain paths:

   ```ini
   MODEL_DIR=D:\models\Qwen4-35B-A3B-FP8
   ZIG=D:\building\zig-aarch64-windows-0.17.0\zig.exe
   NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe
   VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsarm64.bat
   ```

2. Build (vision libraries + toolchain preflight + platform patches + native build):

   ```powershell
   .\scripts\prepare.ps1
   ```

3. Start:

   ```powershell
   .\start.ps1
   ```

   `start.ps1` checks arguments, the previous server, the port and available memory, launches
   `tensorfold-native serve …` as a native process with its own hidden console, waits for readiness
   on `/v1/models`, and runs one real vision smoke request when vision is on. It reports the server
   ready in roughly 90–100 s on this hardware.

### Call it

```powershell
curl.exe http://127.0.0.1:8888/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{"model":"Qwen4-35B-FP8","messages":[{"role":"user","content":"Explain Blackwell cluster split-K in 3 bullets."}],"max_tokens":256}'
```

Served name `Qwen4-35B-FP8`. On a LAN-readable bind this is `http://<this-machine-IP>:8888/v1`.

### Getting the weights

The checkpoint is not redistributed. Obtain it from the official repo and accept its licence:

```powershell
hf download Qwen/Qwen4-35B-A3B-FP8 --max-workers 4
```

then point `MODEL_DIR` at the folder. (The upstream Linux recipe's `hf download` lines are the same.)

Or let this port fetch it for you: menu option **4** asks for the target directory (default from
`.env`'s `MODEL_DIR`; a custom answer is written back to `.env`), probes Hugging Face and
ModelScope by latency, and resumes on re-run. The same fetch standalone:

```powershell
.\scripts\download-model.ps1 -Source auto -TargetDir D:\models\Qwen4-35B-A3B-FP8
```

## Configuration

Resolution order: **process environment → `.env` → built-in default**. `.env` is parsed by regex,
never executed. Defaults live in `scripts/config.ps1`; the variables this deployment exercises:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | — | local `Qwen4-35B-A3B-FP8` checkpoint folder (machine-specific) |
| `SERVED_NAME` | `Qwen4-35B-FP8` | the name the API serves |
| `HOST` / `PORT` | `0.0.0.0` / `8888` | bind address and port |
| `CONTEXT` | `524288` | 512K tokens per stream (up to `1048576` supported) |
| `PARALLEL` | `4` | concurrent streams (the Linux recipe defaults to 16 on 128 GB; this box was verified at 4) |
| `KV_DTYPE` | `fp8` | KV cache precision |
| `MAX_TOKENS` | `8192` | per-reply cap |
| `TEMPERATURE` / `TOP_P` / `TOP_K` | `0.6` / `0.95` / `20` | sampling defaults |
| `THINKING` | `1` | expose the reasoning channel |
| `DRAFTS` | `1` | speculative drafts on (MTP by default) |
| `DFLASH` | `0` | external DFlash2 drafter — **off** by default; `start-dflash2.ps1` forces it on for one call |
| `DFLASH_DIR` | — | DFlash2 drafter checkpoint folder (needed when `DFLASH=1`) |
| `VISION` / `VISION_MAX_IMAGES` | `1` / `50` | multimodal vision support |
| `MEMORY_RESERVE_GIB` | `2` | unified-memory headroom reserve |
| `MEM_NEED_GIB` / `MEM_FLOOR_GIB` | `72` / `8` | start-time memory gate (see below) |
| `ZIG` / `NVCC` / `VCVARS` | — | toolchain paths (machine-specific) |
| `TF_REPO` | engine upstream | the TensorFold engine repository `prepare.ps1` fetches — set to the upstream you trust |
| `DRY_RUN`, `FOREGROUND`, `MEM_CHECK`, `WAIT_TIMEOUT`, `STOP_TIMEOUT` | | script behaviour |

Every `TENSORFOLD_*`, `TF_FLASHNEXT_*` and `TF_QMMF_*` variable reaches the engine, from the
environment or `.env`.

### How `start.ps1` behaves

It mirrors the upstream `start.sh`: regex validation of every value, a `start.lock` against
concurrent starts, an engine-side argument check **before** an old server is stopped, a memory
gate, readiness discovery on `/v1/models`, and one real vision smoke request before it reports
ready. Logs land in `.state\server.out.log` / `.err.log`; `stop.ps1` verifies the PID **and**
command line before stopping anything and gives the process `STOP_TIMEOUT` seconds to exit.

Drafting mode is a per-call choice. `start.ps1` follows `.env` (`DRAFTS` / `DFLASH`);
`start-mtp.ps1` and `start-dflash2.ps1` are thin wrappers that force `-DraftMode mtp` /
`-DraftMode dflash2` for one call — the entry wipe in `config.ps1` clears an environment-set
`DFLASH`, so the mode travels as a parameter. The two modes are mutually exclusive: the engine
refuses `--mtp-confidence` together with `--drafter`, and DFlash2 replaces MTP rather than
stacking on it. `start-dflash2.ps1` passes the upstream Linux recipe's DFlash2 settings: the
drafter from `DFLASH_DIR`, `TF_FLASHNEXT_TAP=6`, `TF_FLASHNEXT_DECODE_GRAPH=0`.

### Environment hygiene (both directions)

`scripts/config.ps1` wipes every recipe, engine and CUDA-family variable *before* reading `.env`,
so a build or a start never inherits another project's environment; and the whole process
environment is snapshotted before `config.ps1` loads and handed back in a `finally` on every exit
path. The shell that ran a script ends exactly as it began. Per-run knobs (`DRY_RUN`,
`FOREGROUND`, `MEM_CHECK`, `WAIT_TIMEOUT`, …) survive the wipe.

## Memory and loading

**A memory gate, on purpose.** Unlike some ports, `start.ps1` does check available unified memory
against a required budget (`MEM_NEED_GIB`, default 72 on this box) and refuses to start when there
is not enough room, because a start that cannot fit the KV pool dies mid-load after burning a full
checkpoint read. `MEM_CHECK=0` starts anyway; the gate skips itself when the memory reading is
unavailable. The engine's own startup line is the real budget:

```text
model 37.82 GiB; 4 streams at once, the engine's own at a 524288-token window (7.69 GiB, in the
model's), 3 more taking 6363 pages of 256 rows (23.03 GiB) as they need them, 24 MiB fixed each,
of 63.2 GiB left after a 2.0 GiB reserve; prompts in passes of up to 4352 rows, a 16.2 GiB prompt
cache; own glue kernels
```

Load took **~92 s** here. Drafts are the built-in MTP (`DRAFTS=1`); `DFLASH=0` keeps the DFlash2
drafter off by default — `start-dflash2.ps1` opts into it per call (see [Known limits](#known-limits)).

## Platform patches (W1 / W2 / W3)

Three minimal, anchored edits let the engine compile and run on `aarch64-windows`. **None touches
runtime inference code.** `prepare.ps1` applies them as exactly-once replacements and refuses to
guess if an anchor does not match exactly once.

- **W1 — `zig/build/cuda.zig`.** Guard the `tf-muse` tool's build behind
  `if (target.result.os.tag != .windows)`. Its rank transport is the POSIX TP session (int fds,
  `/dev/shm`, RDMA verbs), which Windows does not offer; the server does not need it.
- **W2 — `zig/src/platform/optional_libraries.zig`.** libwebp's Windows module is
  `webpdecoder.dll`, not the `.so` soname the Linux loader expects.
- **W3 — `zig/src/**.zig` (diagnostic clocks).** The diagnostic clocks call
  `std.c.clock_gettime`, whose `clockid_t` is `void` on Windows. Route them through
  `@import("sys")` — `std.c` on Linux (a no-op), the Win32-backed `win_c` surface on Windows
  (`QueryPerformanceCounter`). 35 files, 87 sites, diagnostics only.

## Vision dependency provisioning

The engine serves images and structured output through three **optional native ARM64** libraries it
loads at the first request, each pinned exactly:

| Library | Pin |
|---|---|
| `turbojpeg.dll` | libjpeg-turbo **3.1.4.1** |
| `webpdecoder.dll` | libwebp **1.6.0** decoder (`WebPGetDecoderVersion() == 0x010600`) |
| `tfgrammar.dll` | TensorFold grammar (`tfg_*` exports) |

`prepare.ps1` provisions them before building, in four stages: **detect** (a deployed file whose
SHA256 equals the pin is left untouched; `vision-libs.lock.json` makes re-runs zero work),
**acquire** (project codec cache → local lineage → network; everything acquired is cached under its
SHA256, so nothing is ever downloaded twice), **verify** (pinned SHA256 + every export the engine's
restricted loaders look up + the version gate the engine enforces), **persist** (recorded in
`third_party\optional-libs\vision-libs.lock.json`). The libraries land in the project-owned
`third_party\optional-libs`, never in `TensorFold\dist`. `VISION=0` opts out of images entirely.

## Build from source

```powershell
.\scripts\prepare.ps1            # vision libraries + toolchain preflight + patches + build
```

`prepare.ps1` preflights the exact Zig / `nvcc` / `vcvarsarm64` versions, applies W1/W2/W3
idempotently to `TensorFold/`, then builds with
`zig build native -Dsm=121 -Dstrip=true -Dnvcc=<nvcc> --prefix TensorFold\dist --cache-dir .build\zig-cache`,
which installs `TensorFold\dist\native\bin\tensorfold-native.exe`. Switches: `-Clean` (full
rebuild), `-DryRun` (print the plan, change nothing), `-VisionOnly`, `-SkipVision`, `-KeepLogs`.
The truth of a build is `.build\native.err`; the script greps it for `error:` and fails on a hit.
`dist/` belongs to the user — the script only lets `zig build` write its own artifacts there.

## Verification (measured on this hardware)

- **Build**: clean native build in 337 s; `.build\native.err` contains no `error:`;
  `tensorfold-native.exe` is 84,154,880 bytes.
- **Version**: `tensorfold-native --version` → `1.3.8`, exit 0.
- **Load + serve**: `start.ps1` loads the checkpoint in **~92 s** and serves
  `http://0.0.0.0:8888/v1`; `/v1/models`, `/health`, `/metrics` return 200.
- **Vision**: enabled (`--vision`, up to 50 images); a live image request round-trips.
- **Throughput**: measured with the upstream recipe's own benchmark approach (SparkDash: decode
  prose/code at ×1–×4, prefill 1K–256K, quality and tool-eval) under both drafting modes — see
  [Benchmark results](#benchmark-results-sparkdash-this-hardware).

## Benchmark results (SparkDash, this hardware)

Measured on this RTX Spark (GB10, `sm_121`, unified memory) against the served `Qwen4-35B-FP8`
endpoint with SparkDash — 524288-token context, fp8 KV, `temperature=0.7`, `top_k=20`, thinking on.
Both drafting modes are covered: the built-in **MTP** drafts (`DRAFTS=1`, the default) and the
external **DFlash2** drafter (`start-dflash2.ps1`). The tables below are transcribed from the final run of each SparkDash panel (shown underneath),
next to the upstream DGX Spark reference from the root [README.md](README.md)
(© 2026 MiaAI-Lab). Speculative-decode throughput varies run to run with the draft-acceptance rate
at `temperature=0.7`. The upstream tables also cover ×8/×16 concurrency; this port runs
`PARALLEL=4`, so those rows are not measured here.

### Decode Throughput — Prose (`MTP` vs. Opt-In `DFlash2`)

| Concurrency | MTP Agg (/ Stream) | MTP TTFT | DFlash2 Agg (/ Stream) | DFlash2 TTFT |
|---|---|---|---|---|
| **×1** | **96.6 tok/s** *(96.6/str)* | 34 ms | 81.9 tok/s *(81.9/str)* | 39 ms |
| **×2** | **126.3 tok/s** *(64.4/str)* | 48 ms | 104.2 tok/s *(52.8/str)* | 57 ms |
| **×4** | **171.0 tok/s** *(46.2/str)* | 81 ms | 153.0 tok/s *(42.4/str)* | 96 ms |

Upstream reference — 1× DGX Spark ([README.md](README.md), © 2026 MiaAI-Lab):

| Concurrency | MTP Agg (/ Stream) | MTP TTFT | DFlash2 Agg (/ Stream) | DFlash2 TTFT |
|---|---|---|---|---|
| **×1** | 70.9 tok/s *(70.9/str)* | 83 ms | **79.4 tok/s** *(79.4/str)* | 93 ms |
| **×2** | **107.8 tok/s** *(58.0/str)* | 133 ms | 104.6 tok/s *(53.8/str)* | 140 ms |
| **×4** | **155.1 tok/s** *(41.0/str)* | 222 ms | 146.2 tok/s *(39.6/str)* | 234 ms |

### Decode Throughput — Code (`MTP` vs. Opt-In `DFlash2`)

| Concurrency | MTP Agg (/ Stream) | MTP TTFT | DFlash2 Agg (/ Stream) | DFlash2 TTFT |
|---|---|---|---|---|
| **×1** | 112.5 tok/s *(112.5/str)* | 32 ms | **122.8 tok/s** *(122.8/str)* | 37 ms |
| **×2** | **170.7 tok/s** *(88.5/str)* | 47 ms | 169.0 tok/s *(91.0/str)* | 52 ms |
| **×4** | **219.8 tok/s** *(62.1/str)* | 79 ms | 195.6 tok/s *(50.3/str)* | 95 ms |

Upstream reference — 1× DGX Spark ([README.md](README.md), © 2026 MiaAI-Lab):

| Concurrency | MTP Agg (/ Stream) | MTP TTFT | DFlash2 Agg (/ Stream) | DFlash2 TTFT |
|---|---|---|---|---|
| **×1** | 85.0 tok/s *(85.0/str)* | 131 ms | **86.1 tok/s** *(86.1/str)* | 136 ms |
| **×2** | 111.5 tok/s *(61.1/str)* | 194 ms | **148.7 tok/s** *(80.0/str)* | 198 ms |
| **×4** | 156.7 tok/s *(44.1/str)* | 321 ms | **172.7 tok/s** *(49.2/str)* | 345 ms |

### Prefill Throughput — 4K to 256K Context (`MTP` vs. Opt-In `DFlash2`)

| Context | Prompt Tokens | MTP Prefill (TTFT) | DFlash2 Prefill (TTFT) |
|---|---|---|---|
| **4K** | ~4,143 | 6,558.3 tok/s *(723 ms)* | **6,633.8 tok/s** *(719 ms)* |
| **8K** | 8,242 | 6,359.6 tok/s *(1.39 s)* | **6,547.6 tok/s** *(1.35 s)* |
| **16K** | ~16,432 | 6,365.9 tok/s *(2.67 s)* | **6,561.6 tok/s** *(2.60 s)* |
| **32K** | ~32,817 | 6,244.5 tok/s *(5.35 s)* | **6,488.7 tok/s** *(5.15 s)* |
| **64K** | ~65,584 | 6,106.6 tok/s *(10.83 s)* | **6,370.9 tok/s** *(10.39 s)* |
| **128K** | 131,118 | 5,873.8 tok/s *(22.41 s)* | **6,153.0 tok/s** *(21.40 s)* |
| **256K** | ~262,195 | 5,444.6 tok/s *(48.25 s)* | **5,727.6 tok/s** *(45.87 s)* |

Upstream reference — 1× DGX Spark ([README.md](README.md), © 2026 MiaAI-Lab):

| Context | Prompt Tokens | MTP Prefill (TTFT) | DFlash2 Prefill (TTFT) |
|---|---|---|---|
| **4K** | ~4,145 | **6,534.8 tok/s** *(757 ms)* | 6,443.8 tok/s *(764 ms)* |
| **8K** | 8,243 | 5,707.8 tok/s *(1.57 s)* | **5,775.9 tok/s** *(1.55 s)* |
| **16K** | ~16,430 | 5,387.6 tok/s *(3.17 s)* | **5,550.6 tok/s** *(3.08 s)* |
| **32K** | ~32,820 | 5,288.7 tok/s *(6.33 s)* | **5,377.7 tok/s** *(6.22 s)* |
| **64K** | ~65,585 | 4,939.8 tok/s *(13.40 s)* | **5,064.7 tok/s** *(13.07 s)* |
| **128K** | 131,121 | 4,802.7 tok/s *(27.42 s)* | **4,953.1 tok/s** *(26.59 s)* |
| **256K** | ~262,195 | 4,526.9 tok/s *(58.04 s)* | **4,654.9 tok/s** *(56.45 s)* |

These numbers meet or exceed the upstream DGX Spark reference on every prefill row and on 11 of
the 12 comparable decode cells.

### SparkDash panels (final runs)

| | MTP | DFlash2 |
|---|---|---|
| Decode — prose | ![MTP prose decode](results_rtx_spark/mtp/prose.png) | ![DFlash2 prose decode](results_rtx_spark/dflash2/prose.png) |
| Decode — code | ![MTP code decode](results_rtx_spark/mtp/code.png) | ![DFlash2 code decode](results_rtx_spark/dflash2/code.png) |
| Prefill 1K–256K | ![MTP prefill](results_rtx_spark/mtp/prefill.png) | ![DFlash2 prefill](results_rtx_spark/dflash2/prefill.png) |
| Quality | ![MTP quality](results_rtx_spark/mtp/quality.png) | ![DFlash2 quality](results_rtx_spark/dflash2/quality.png) |
| Tool-eval bench | ![MTP tool eval](results_rtx_spark/mtp/tool_eval_bench.png) | ![DFlash2 tool eval](results_rtx_spark/dflash2/tool_eval_bench.png) |

## Known limits

- **No CUDA image decode.** The engine has no `nvjpeg` path; vision decoding runs on the CPU
  through the vendored ARM64 codec libraries. This is upstream engine behaviour, not a port
  limitation.
- **DFlash2 is selectable but not the default.** `start-dflash2.ps1` (or `-DraftMode dflash2`)
  starts the upstream Linux recipe's DFlash2 drafter with its settings (tap 6, decode graph off);
  the default stays MTP. The DFlash2 path is benchmarked alongside MTP (see
  [Benchmark results](#benchmark-results-sparkdash-this-hardware)). Looped recurrent depth and the
  Cyber-Frost variant remain upstream opt-ins this port neither verifies nor disables.
- **Toolchain paths are machine-specific.** `ZIG`, `NVCC`, `VCVARS` and `MODEL_DIR` must be set per
  machine in `.env`.
- **Patch anchors are version-sensitive.** W1/W2/W3 are anchored to a specific `TensorFold/` source
  state; if the vendored engine moves, the anchors must be re-verified (`prepare.ps1` fails loudly
  rather than guessing).
- **Windows PowerShell 5.1.** The scripts target Windows PowerShell 5.1; they are UTF-8-with-BOM
  and pure CRLF so 5.1 decodes them correctly.

## What is not included

- The ~56 GiB checkpoint is never bundled. Obtain `Qwen/Qwen4-35B-A3B-FP8` and accept its licence.
- The Docker build/runtime tiers and the 1M-context KV profiles belong to the upstream Linux
  recipe, not to this port.
- No GPLv2+ FFmpeg/x264/x265/vmaf binaries. The engine's optional runtime DLLs are limited to
  non-copyleft components (turbojpeg, libwebp, xgrammar grammar), each under its own permissive
  licence.

## Licence and notices

The upstream recipe and its scripts are **Apache License 2.0** (© 2026 MiaAI-Lab), preserved
unchanged in [LICENSE](LICENSE). The engine is TensorFold (© the TensorFold contributors); the
model is `Qwen/Qwen4-35B-A3B-FP8` by the Qwen team. The full upstream attribution lives in
[NOTICE](NOTICE); the changes made for this port are listed in this README.
