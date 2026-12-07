//! Col-parallel gate/up + Row-parallel down shared expert: zero collectives inside shared expert (summed with MoE AllReduce).
const wt = @import("cuda_prompt_wt.zig");
const mixed = @import("cuda_mixed_experts.zig");

fn isPrompt(self: anytype) bool {
    return if (comptime @hasField(@TypeOf(self.*), "hooks")) self.hooks.prompt else false;
}

/// Compute this rank's shared expert contribution [n, dims] FP32 into s.shared_out on `st` (0 collectives).
pub fn runOutOn(self: anytype, st: @import("cuda").Stream, native: *const mixed.Owned, n: usize) !void {
    const s = self.s;
    const dims = wt.dims;
    const glue = self.tri.own orelse return error.NativeGlueRequired;
    const width = if (native.split_shared) native.shared_width / native.world else native.shared_width;
    const prompt = isPrompt(self);
    const fused_gu = if (native.shared_gu) |gu| if (gu.activeWeight(n, prompt)) |gw|
        try self.k.native_lane.tryMatmulSwiGLU(st, s.mixed, dims, n, gw, s.shared_act)
    else
        false else false;
    if (!fused_gu) {
        const w0 = native.shared[0].activeWeight(n, prompt).?;
        const w1 = native.shared[1].activeWeight(n, prompt).?;
        try self.k.nativeMatmul(st, s.mixed, dims, n, w0, s.shared_gate, s.native_part, .bf16);
        if (w0.mode == .fp8g and w1.mode == .fp8g) {
            try self.k.nativeMatmulReuse(st, s.mixed, dims, n, w1, s.shared_up, s.native_part, .bf16);
        } else {
            try self.k.nativeMatmul(st, s.mixed, dims, n, w1, s.shared_up, s.native_part, .bf16);
        }
        try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, width);
    }
    try self.k.nativeMatmul(st, s.shared_act, width, n, native.shared[2].activeWeight(n, prompt).?, s.shared_out, s.native_part, .f32);
}

/// Compute this rank's shared expert contribution [n, dims] FP32 into s.shared_out (0 collectives).
pub fn runOut(self: anytype, native: *const mixed.Owned, n: usize) !void {
    return runOutOn(self, self.stream, native, n);
}

/// Gate+Up+SwiGLU into s.shared_act (returns true if s.shared_act now holds producer-packed kin() E4M3 + FP32 scales!).
pub fn runGu(self: anytype, native: *const mixed.Owned, n: usize, reuse_mixed_q: bool) !bool {
    const s = self.s;
    const dims = wt.dims;
    const glue = self.tri.own orelse return error.NativeGlueRequired;
    const width = if (native.split_shared) native.shared_width / native.world else native.shared_width;
    const prompt = isPrompt(self);
    if (native.shared_gu) |gu| if (gu.activeWeight(n, prompt)) |gw| if (native.shared[2].activeWeight(n, prompt)) |dw| {
        const down_w8a8 = self.k.native_lane.usesPromptFp8g(n, dw) or self.k.native_lane.usesMidFp8g(n, dw);
        if (down_w8a8) {
            const xq_bytes = (n * width + 255) / 256 * 256;
            if (try self.k.native_lane.tryMatmulSwiGLUQuant(self.stream, s.mixed, dims, n, gw, s.shared_act, s.shared_act + xq_bytes, reuse_mixed_q)) {
                return true;
            }
        }
        if (try self.k.native_lane.tryMatmulSwiGLU(self.stream, s.mixed, dims, n, gw, s.shared_act)) return false;
    };
    const w0 = native.shared[0].activeWeight(n, prompt).?;
    const w1 = native.shared[1].activeWeight(n, prompt).?;
    try self.k.nativeMatmul(self.stream, s.mixed, dims, n, w0, s.shared_gate, s.native_part, .bf16);
    if (w0.mode == .fp8g and w1.mode == .fp8g) {
        try self.k.nativeMatmulReuse(self.stream, s.mixed, dims, n, w1, s.shared_up, s.native_part, .bf16);
    } else {
        try self.k.nativeMatmul(self.stream, s.mixed, dims, n, w1, s.shared_up, s.native_part, .bf16);
    }
    try glue.sharedSwiGLU(self.stream, s.shared_gate, s.shared_up, s.shared_act, n, width);
    return false;
}

/// Weighted down projection from s.shared_act (pre-quantized E4M3 if `from_q`, else BF16) into s.moe_f32.
pub fn runDownWeighted(self: anytype, native: *const mixed.Owned, n: usize, from_q: bool) !void {
    const s = self.s;
    const dims = wt.dims;
    const width = if (native.split_shared) native.shared_width / native.world else native.shared_width;
    const dw = native.shared[2].activeWeight(n, isPrompt(self)).?;
    if (from_q) {
        const xq_bytes = (n * width + 255) / 256 * 256;
        if (try self.k.native_lane.tryMatmulF32WeightedFromQ(self.stream, s.shared_act, s.shared_act + xq_bytes, n, dw, s.moe_f32, s.wts, s.slots)) return;
    }
    if (try self.k.native_lane.tryMatmulF32Weighted(self.stream, s.shared_act, width, n, dw, s.moe_f32, s.wts, s.slots)) return;
    try self.k.nativeMatmul(self.stream, s.shared_act, width, n, dw, s.shared_out, s.native_part, .f32);
    try self.k.fp8.sharedWeightedInit(self.stream, s.shared_out, s.wts, s.moe_f32, n, dims, s.slots);
}

/// Fused prefill shared expert directly weighted into s.moe_f32 (eliminates 40 sharedWeightedInit + 40 quant_fp8g + 2.94 GB/chunk!).
pub fn runOutWeighted(self: anytype, native: *const mixed.Owned, n: usize, reuse_mixed_q: bool) !void {
    const from_q = try runGu(self, native, n, reuse_mixed_q);
    try runDownWeighted(self, native, n, from_q);
}

/// Write this rank's shared expert contribution into s.y's shared slot (summed by the MoE AllReduce across ranks).
pub fn run(self: anytype, native: *const mixed.Owned, n: usize) !void {
    if (!native.split_shared and native.rank != 0) return;
    const s = self.s;
    const dims = wt.dims;
    const glue = self.tri.own orelse return error.NativeGlueRequired;
    const prompt = isPrompt(self);
    if (!native.split_shared) {
        const fused_gu = if (native.shared_gu) |gu| if (gu.activeWeight(n, prompt)) |gw|
            try self.k.native_lane.tryMatmulSwiGLU(self.stream, s.mixed, dims, n, gw, s.shared_act)
        else
            false else false;
        if (!fused_gu) {
            const w0 = native.shared[0].activeWeight(n, prompt).?;
            const w1 = native.shared[1].activeWeight(n, prompt).?;
            try self.k.nativeMatmul(self.stream, s.mixed, dims, n, w0, s.shared_gate, s.native_part, .bf16);
            if (w0.mode == .fp8g and w1.mode == .fp8g) {
                try self.k.nativeMatmulReuse(self.stream, s.mixed, dims, n, w1, s.shared_up, s.native_part, .bf16);
            } else {
                try self.k.nativeMatmul(self.stream, s.mixed, dims, n, w1, s.shared_up, s.native_part, .bf16);
            }
            try glue.sharedSwiGLU(self.stream, s.shared_gate, s.shared_up, s.shared_act, n, native.shared_width);
        }
        return @import("cuda_batch_side.zig").down(self, self.stream, s.shared_act, native, n);
    }
    try runOut(self, native, n);
    try glue.sharedScatter(self.stream, s.shared_out, s.y, n, dims, s.slots);
}
