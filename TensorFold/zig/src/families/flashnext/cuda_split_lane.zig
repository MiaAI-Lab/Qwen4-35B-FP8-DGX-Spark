//! Row-parallel output projections: local matmul over rank-local heads into BF16, single BF16 AllReduce, widen to FP32.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const ops = @import("cuda_batch_ops.zig");
const moe_native = @import("cuda_moe_native.zig");
const Layer = @import("cuda_prompt_load.zig").Layer;

const dims = wt.dims;
const out_sk = wt.out_sk;

/// Minimum rows for single-rank BF16 out_proj (MODE=5): at least `prompt_fp8g_rows` (128) and `fact_rows`.
pub const single_rank_bf16_min_rows: usize = cuda.qmmf.prompt_fp8g_rows;

/// Strict X1 pass-kind guard for single-rank (world == 1) BF16 `out_proj`/`o_proj` straight into `s.branch` (MODE=5).
/// Requires `is_prompt` (`hooks.prompt`), never row count alone, preserving exact FP32 `s.part` (MODE=4) on all
/// decode/verify batches, on short `n < 128` prompt chunks (even at default `TF_FLASHNEXT_FACT_ROWS=64`),
/// and whenever `TF_FLASHNEXT_NVFP4_DIRECT=0`.
pub fn useSingleRankBf16Out(collective: bool, is_prompt: bool, n: usize, fact_rows: usize, branch: u64) bool {
    return !collective and is_prompt and branch != 0 and n >= @max(fact_rows, single_rank_bf16_min_rows) and moe_native.nvfp4DirectOn();
}

/// Compute local partial out_proj/o_proj [n, dims] in BF16, AllReduce BF16 across ranks, and widen to FP32 s.part.
pub fn out(self: anytype, x: u64, xs: u64, lw: *const Layer) !usize {
    return outOpt(self, x, xs, lw, false);
}

/// Same as `out`, skipping `tf_qmmf_quant_fp8g` when producer (`wy3::out_norm` / `gdn_norm_bf16_shift`) wrote `fp8_q` directly.
pub fn outReuse(self: anytype, x: u64, xs: u64, lw: *const Layer, reuse_quant: bool) !usize {
    return outOpt(self, x, xs, lw, reuse_quant);
}

fn outOpt(self: anytype, x: u64, xs: u64, lw: *const Layer, reuse_quant: bool) !usize {
    const s = self.s;
    const n = self.rows;
    const is_prompt = if (comptime @hasField(@TypeOf(self.*), "hooks")) self.hooks.prompt else false;
    const active_out = lw.out.activeWeight(n, is_prompt);
    const cut = lw.dense_cut orelse {
        // Single-rank (world == 1) prompt out_proj/o_proj: write BF16 straight into s.branch (MODE=5),
        // halving branch DRAM traffic on long prefill (n >= max(fact_rows, 128)); decode/verify stays FP32 MODE=4.
        if (comptime @hasField(@TypeOf(self.*), "out_bf16") and @hasField(@TypeOf(self.*), "hooks")) {
            if (useSingleRankBf16Out(self.m.collective != null, is_prompt, n, self.k.forms.fact_rows, s.branch)) {
                if (active_out) |native| {
                    if (reuse_quant) {
                        try self.k.nativeMatmulReuse(self.stream, x, native.k, n, native, s.branch, s.native_part, .bf16);
                    } else {
                        try self.k.nativeMatmul(self.stream, x, native.k, n, native, s.branch, s.native_part, .bf16);
                    }
                    self.out_bf16 = true;
                    return 1;
                }
            }
        }
        if (reuse_quant) {
            if (active_out) |native| {
                try self.k.nativeMatmulReuse(self.stream, x, native.k, n, native, s.part, s.native_part, .f32);
                return 1;
            }
        }
        return self.lane(x, xs, lw.out, s.dummy, s.part, n, out_sk);
    };
    const native = active_out orelse return error.UnexpectedTensor;
    const c = self.m.collective orelse return error.TensorParallelUnavailable;
    const width = lw.heads.valueDim();
    if (n == 0 or n > s.cap or lw.heads.eql(.full) or cut.width() != width or
        cut.from != c.rank * width or native.n != dims or native.k != width) return error.UnexpectedTensor;
    if (reuse_quant) {
        try self.k.nativeMatmulReuse(self.stream, x, width, n, native, s.branch, s.native_part, .bf16);
    } else {
        try self.k.nativeMatmul(self.stream, x, width, n, native, s.branch, s.native_part, .bf16);
    }
    if (comptime @hasField(@TypeOf(self.*), "out_ipc_bf16")) {
        if (self.defer_out_ipc and c.canFusedHc(n)) {
            self.out_ipc_bf16 = true;
            self.out_bf16 = true;
            return 1;
        }
    }
    if (comptime @hasField(@TypeOf(self.*), "out_ipc_ar2_bf16")) {
        if (self.defer_out_ar2 and c.canAr2HcWb(n)) {
            self.out_ipc_ar2_bf16 = true;
            self.out_bf16 = true;
            return 1;
        }
    }
    try c.sumBf16(self.stream, s.branch, n * dims);
    if (comptime @hasField(@TypeOf(self.*), "out_bf16")) {
        self.out_bf16 = true;
    } else {
        try ops.bf16ToF32(self.k, self.stream, s.branch, s.part, n * dims);
    }
    return 1;
}

test {
    _ = @import("cuda_dense_split.zig");
    if (@import("builtin").os.tag != .windows) _ = @import("cuda_split_lane_test.zig");
}
