# Qwen4-35B-A3B NVFP4 (`w3-delusional`) for 1x DGX Spark / ASUS Ascent GX10

Optimized single-node GB10 (`sm_121`, 128 GB) branch built on top of `MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark` (`7d12c29`) with patches `0001–0009` applied in `TensorFold/` and `start.sh`.

## Quickstart (on any DGX Spark / ASUS Ascent GX10)

```bash
git clone -b w3-delusional https://github.com/aleka07/Qwen4-35B-FP8-DGX-Spark.git
cd Qwen4-35B-FP8-DGX-Spark

# 1. Build the patched TensorFold image (tensorfold:source)
./scripts/rebuild.sh --full

# 2. Download NVFP4 weights + DFlash2 drafter (if not already present)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir "$HOME/models/Qwen4-35B-A3B-NVFP4"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$HOME/models/Qwen4-35B-A3B-Dflash2"

# 3. Copy the tuned config and start on :8888
cp env.nvfp4.example .env
./start.sh
```

## Verified Performance (1x ASUS Ascent GX10, GB10 `sm_121`)
- **1x novel (`--thinking on`):** `113.4` prose · `150.4` code · `199.8` JSON · `159.2` agentic · `351.6 tok/s` copy-burst
- **Batch (`4x / 8x / 16x`):** `224.9 / 335.1 / 435.3 tok/s`
- **Cold prefill:** `5,859 tok/s` (38.5K, warm `0.276 s`) · `5,671 tok/s` (86K, warm `0.367 s`)
- **Context & memory:** `1M` (`1,048,576`) max context, `4.08M` FP8 KV pool + `24 GiB` CoW prompt cache (`48–60 GiB` free RAM)
- **Quality (422-task suite):** HumanEval+ `96.95%` base / `91.46%` plus, AIME 24/25 `43/60` (`71.7%`), GPQA Diamond `150/198` (`75.8%`), Contour 2 `121.6K` `10/10` tools
