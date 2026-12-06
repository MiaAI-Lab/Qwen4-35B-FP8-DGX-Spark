//! A decode or verify pass's shared expert on its own stream beside the routed experts (TF_FLASHNEXT_SHARED_SIDE).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");

const dims = wt.dims;

/// On by default: its slot rows of y are apart from the routed experts', so the bits match; =0 runs it after them.
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_SHARED_SIDE", true) catch true;
}

/// The shared expert's stream and the two points it forks and joins at.
pub const Side = struct {
    stream: cuda.Stream,
    fork: cuda.Event,
    join: cuda.Event,

    pub fn init(d: *const cuda.Driver) !Side {
        var st = try cuda.Stream.init(d, true);
        errdefer st.deinit();
        var f = try cuda.Event.init(d, false);
        errdefer f.deinit();
        return .{ .stream = st, .fork = f, .join = try cuda.Event.init(d, false) };
    }

    pub fn deinit(x: *Side) void {
        x.stream.synchronize() catch {};
        x.join.deinit();
        x.fork.deinit();
        x.stream.deinit();
    }
};

fn activeOf(p: anytype, m: usize, is_prompt: bool) ?cuda.qmmf.Weight {
    return if (comptime @hasDecl(@TypeOf(p), "activeWeight")) p.activeWeight(m, is_prompt) else p.native;
}

/// The shared expert over the pass's `n` rows on `st`: fused gate+up+SwiGLU (or 3 launches), then down into y's slot.
pub fn run(pass: anytype, st: cuda.Stream, native: anytype, n: usize) !void {
    const s = pass.s;
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    const prompt = if (comptime @hasField(@TypeOf(pass.*), "hooks")) pass.hooks.prompt else false;
    const fused_gu = if (comptime @hasField(@TypeOf(native.*), "shared_gu"))
        (if (native.shared_gu) |gu| (if (activeOf(gu, n, prompt)) |gw|
            try pass.k.native_lane.tryMatmulSwiGLU(st, s.mixed, dims, n, gw, s.shared_act)
        else
            false) else false)
    else
        false;
    if (!fused_gu) {
        const w0 = activeOf(native.shared[0], n, prompt).?;
        const w1 = activeOf(native.shared[1], n, prompt).?;
        try pass.k.nativeMatmul(st, s.mixed, dims, n, w0, s.shared_gate, s.native_part, .bf16);
        try pass.k.nativeMatmul(st, s.mixed, dims, n, w1, s.shared_up, s.native_part, .bf16);
        try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, native.shared_width);
    }
    try down(pass, st, s.shared_act, native, n);
}

/// The whole shared down into y's slot at any eligible rows (faster than the prompt tile and scatter); else scatter.
pub fn down(pass: anytype, st: cuda.Stream, input: u64, native: anytype, n: usize) !void {
    const s = pass.s;
    const prompt = if (comptime @hasField(@TypeOf(pass.*), "hooks")) pass.hooks.prompt else false;
    const w = activeOf(native.shared[2], n, prompt).?;
    if (w.n == dims and cuda.qmmf_shared.eligible(pass.k.native_lane, n, w, native.shared_width, s.slots * dims))
        return pass.k.native_lane.matmulF32Strided(st, input, native.shared_width, n, w, s.y + (s.slots - 1) * dims * 4, s.slots * dims);
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    try pass.k.nativeMatmul(st, input, native.shared_width, n, w, s.shared_out, s.native_part, .f32);
    try glue.sharedScatter(st, s.shared_out, s.y, n, dims, s.slots);
}

/// After y is cleared: the shared expert forked onto the side stream (one GPU, not a prompt fill), or null.
/// Also declines when `n >= 128` and any active shared weight is `.fp8g` (avoids `l.fp8_q` cross-stream collision at 16x8 decode verify).
pub fn fork(pass: anytype, native: anytype, n: usize) !?Side {
    const x = pass.s.side orelse return null;
    if (native.rank != 0 or native.world != 1 or pass.hooks.prompt) return null;
    if (n >= cuda.qmmf.prompt_fp8g_rows) {
        if (activeOf(native.shared[0], n, false)) |w0| if (w0.mode == .fp8g) return null;
        if (activeOf(native.shared[1], n, false)) |w1| if (w1.mode == .fp8g) return null;
        if (activeOf(native.shared[2], n, false)) |w2| if (w2.mode == .fp8g) return null;
    }
    try x.fork.record(pass.stream);
    try x.stream.wait(x.fork);
    try run(pass, x.stream, native, n);
    try x.join.record(x.stream);
    return x;
}

/// After the routed experts: the forked shared expert joined, or run here on rank 0 as before.
pub fn join(pass: anytype, side: ?Side, native: anytype, n: usize) !void {
    if (side) |x| return pass.stream.wait(x.join);
    if (native.rank == 0) try run(pass, pass.stream, native, n);
}
