# `gx10-11` `Qwen4-35B-A3B` NVFP4 — Wave 3 Final Patch Manifest (`gx10-11-w3-final`)

- **Date:** 2026-12-07
- **Upstream Base Recipe:** `MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark` @ `7d12c29610`
- **TensorFold Source Commit:** `913894b` (`w3-delusional` stack)
- **Deployed Docker Image:** `tensorfold-qwen4:w3-delusional` (`id=9b4d82871736`, base `tensorfold-qwen4:w0-stock` `8168ac388b27`)
- **Binary:** `/opt/tensorfold/native/bin/tensorfold-native` (`1.3.8`)
  - **SHA-256:** `ed4189d388e4008c3d607b859a1fdc6f1a773d91b3a541d992088c648f1186f0`
- **Grammar Library:** `/opt/tensorfold/native/lib/libtfgrammar.so` (xgrammar `v0.2.8`)
  - **SHA-256:** `9b3e33f8baa810427548ebc04ac80f9ef98e7281298e6df8410d9d0e84c88b31`
- **Rollback Anchors (preserved):** `tensorfold-qwen4:w0-stock`, `tensorfold-qwen4:w2-exact`, `tensorfold-qwen4:w1-fieldsfix`, `scripts/local.sh.w0-stock-bak`, `start.sh.w0-stock-bak`

## Canonical Patches (`0001–0009`)

| # | Patch File | SHA-256 | Summary |
| --- | --- | --- | --- |
| 0001 | `0001-reasoning-effort-off.patch` | `ceae23a4203480240db04978cff9b7bb49f61cdd11f7ab338496ae2f7b5ffe00` | Map `reasoning_effort="none"` to Qwen4 `"off"` in `fields.zig` |
| 0002 | `0002-start-sh-env-forwarding.patch` | `3f7edf05aea7d104427adecdf6b2d8be9a09a966d0083c3b3e24399f513de649` | Forward caller `TF_*` / `TENSORFOLD_*` env vars in `start.sh` |
| 0003 | `0003-g1-dflash2-batch-and-tap-graphs.patch` | `7c9d2fd2d2f4f0a6e5a3a6c3f6b448fff3920ba8aa0f17e57bf8d9ad6101d9f6` | G1: DFlash2 batch drafting `1..128`, device-table tap graphs, head-row pruning |
| 0004 | `0004-g2-nvfp4-prefill-direct-and-hc.patch` | `86e641c92e93bba5284f65bbc04c1acabf193954ccce64ce0fc475fd0b6702bd` | G2: Direct NVFP4 prefill reduction, single-rank BF16 `out_proj`, vectorized HC, cut-aware WY |
| 0005 | `0005-g4-exact-decode-pipeline.patch` | `e505bb44746db7436af38be37583aa5dea27abac96db05494f35c53569dccd24` | G4: NVFP4 fused top-k plan (`M<=16`), decode expert PDL, split `in_proj_{b,a}` |
| 0006 | `0006-g5-selective-nvfp4-decode-weights.patch` | `edf8257d6794d385e4322fd81451a36e63aec190c10354c35f9acd529d4055ba` | G5: Selective load-time NVFP4 decode weights (`GDN/SHARED/QSA/HEAD_FP4`) + dual `.fp8g` prefill copy |
| 0007 | `0007-opt-in-zero-spill-prompt-swiglu.patch` | `4949ee5e392c4acf96310fbd720845a4ace4b8ac36adff1bd28342b4b135abd2` | Opt-in zero-spill `tf_nvfp4_prompt_swiglu` (`TF_FLASHNEXT_PROMPT_SWIGLU=1`) |
| 0008 | `0008-flashnext-native-openai-logprobs.patch` | `0365b1db45a439f0c713ecc62a93fb3b0002fe0391bfc467ba6bb6284b5c139e` | Native OpenAI `logprobs`/`top_logprobs` with DFlash2 forwarding |
| 0009 | `0009-w3-shared-graph-and-outproj-guard.patch` | `caadafc80c6b2ee99893d3805c4f8626c10c147dce66abdcb605dee1f687a396` | Unlock `SharedKey` graph replay (`85.9%`) + hardened single-rank BF16 `out_proj` guard |
