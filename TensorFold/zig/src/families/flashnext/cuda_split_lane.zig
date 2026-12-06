//! Row-parallel output projections: local matmul over rank-local heads into BF16, single BF16 AllReduce, widen to FP32.
const wt = @import("cuda_prompt_wt.zig");
const ops = @import("cuda_batch_ops.zig");
const Layer = @import("cuda_prompt_load.zig").Layer;

const dims = wt.dims;
const out_sk = wt.out_sk;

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
        // Single-rank (world == 1) prompt out_proj/o_proj: round once to BF16 straight into s.branch (MODE=5),
        // bit-identical to .f32 -> MODE=4 (sl.count == 1) while saving 2x branch DRAM traffic (strict Red1 X1 gate).
        if (comptime @hasField(@TypeOf(self.*), "out_bf16") and @hasField(@TypeOf(self.*), "hooks")) {
            if (self.m.collective == null and is_prompt and n >= self.k.forms.fact_rows and s.branch != 0) {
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
