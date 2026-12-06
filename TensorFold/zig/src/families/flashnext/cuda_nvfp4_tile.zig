//! Flash Next's NVFP4 expert tile: prompt tiles from factRows() rows, the 16-pair decode form below; same bits.
const std = @import("std");
const cuda = @import("cuda");

/// Rows from which NVFP4 experts take the prompt tiles (TF_FLASHNEXT_FACT_ROWS, 0 never), read once at load.
pub fn factRows() usize {
    // the startup check refused every malformed value already, so a plain default stands here
    const r = @import("sys").environment.read(usize, "TF_FLASHNEXT_FACT_ROWS", 64) catch 64;
    return if (r == 0) std.math.maxInt(usize) else r;
}

/// Opt-in zero-spill prefill gate-up (`tf_nvfp4_prompt_swiglu`, 209 regs, 0 B stack/spills, exact BF16 e2m1*e4m3 W4A16 dequant).
pub fn promptSwiglu() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_PROMPT_SWIGLU", false) catch false;
}

/// Pairs a routed item holds for an n-row pass: the prompt tile's, an expert's weights read once an item, or 16.
pub fn size(k: anytype, n: usize) usize {
    return if (n >= k.forms.fact_rows) cuda.experts.promptTile(.nvfp4) else 16;
}

/// Prompt tiles may select the K32 pipeline; decode calls take the decode form in equal waves; same bits.
pub fn run(k: anytype, pt: usize, s: cuda.Stream, epi: cuda.experts.Epi, in: cuda.experts.Rows, l: cuda.experts.Layer, p: cuda.grouped.Plan, out: u64, items: usize, skip: i32) !void {
    if (pt != 16) if (k.expert_tile) |*tile| if (tile.takes(epi)) return tile.run(s, epi, in, l, p, out, items, skip);
    const launch = if (pt == 16) &cuda.experts_waves.run else &cuda.experts.Nvfp4Experts.runFact;
    return launch(&k.nvfp4, s, epi, in, l, p, out, items, skip);
}

/// Pass-kind-gated dispatch: when `is_prompt` (`hooks.prompt`) and `TF_FLASHNEXT_PROMPT_SWIGLU=1` (and no K32 tile overrides),
/// dispatches NVFP4 SwiGLU gate-up to precompiled zero-spill `tf_nvfp4_prompt_swiglu` (decode strictly keeps `runFact`/`waves`).
pub fn runFor(k: anytype, pt: usize, s: cuda.Stream, epi: cuda.experts.Epi, in: cuda.experts.Rows, l: cuda.experts.Layer, p: cuda.grouped.Plan, out: u64, items: usize, skip: i32, is_prompt: bool) !void {
    if (pt != 16 and is_prompt and epi == .up and !l.relu2 and k.expert_tile == null) {
        const use_prompt = if (comptime @hasField(@TypeOf(k.*), "forms") and @hasField(@TypeOf(k.forms), "prompt_swiglu"))
            k.forms.prompt_swiglu
        else
            false;
        if (use_prompt) return k.nvfp4.runPrompt(s, epi, in, l, p, out, items, skip);
    }
    return run(k, pt, s, epi, in, l, p, out, items, skip);
}

test {
    _ = @import("cuda_nvfp4_tile_test.zig");
}
