//! Block-FP8 routed experts: E4M3 weights, F32 128x128 weight_scale_inv, packed for Fp8Experts (W8A16).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const experts = @import("cuda_modelopt_experts.zig");
const threads = @import("cuda_modelopt_threads.zig");
const fx = cuda.experts.Fp8Experts;

const blk = fx.block;
const direct_readers = 4;

/// One expert's share of each buffer: gate|up words, down words, f32 scales (gate then up), down scales.
pub const Expert = struct { up: []u32, down: []u32, up_scale: []f32, down_scale: []f32 };

/// The words and scales one expert takes in each buffer, `width` intermediate channels by `dims` model columns.
pub const Shape = struct {
    up: usize,
    down: usize,
    up_scale: usize,
    down_scale: usize,

    pub fn of(dims: usize, width: usize) !Shape {
        if (dims == 0 or width == 0 or dims % blk != 0 or width % blk != 0) return error.UnexpectedTensor;
        const weights = std.math.mul(usize, dims, width) catch return error.UnexpectedTensor;
        const blocks = (dims / blk) * (width / blk);
        return .{ .up = weights / 2, .down = weights / 4, .up_scale = 2 * blocks, .down_scale = blocks };
    }
};

const Fp8View = struct {
    gate_w: []const u8,
    up_w: []const u8,
    down_w: []const u8,
    gate_s: []const u8,
    up_s: []const u8,
    down_s: []const u8,
    gate_s_t: core.safetensors.Tensor,
    up_s_t: core.safetensors.Tensor,
    down_s_t: core.safetensors.Tensor,
};

fn Ahead(comptime S: type) type {
    return struct {
        store: S,
        pub fn get(self: @This(), name: []const u8) !core.safetensors.Tensor {
            return self.store.holdAhead(name);
        }
    };
}

fn Direct(comptime S: type) type {
    return struct {
        store: S,
        pub fn get(self: @This(), name: []const u8) !core.safetensors.Tensor {
            return self.store.hold(name);
        }
    };
}

fn weightPtrs(part_views: []Fp8View, ptrs: []*[]const u8) []*[]const u8 {
    for (part_views, 0..) |*v, j| {
        ptrs[3 * j] = &v.gate_w;
        ptrs[3 * j + 1] = &v.up_w;
        ptrs[3 * j + 2] = &v.down_w;
    }
    return ptrs[0 .. 3 * part_views.len];
}

fn scalePtrs(all_views: []Fp8View, ptrs: []*[]const u8) []*[]const u8 {
    for (all_views, 0..) |*v, j| {
        ptrs[3 * j] = &v.gate_s;
        ptrs[3 * j + 1] = &v.up_s;
        ptrs[3 * j + 2] = &v.down_s;
    }
    return ptrs[0 .. 3 * all_views.len];
}

const PackWork = struct {
    views: []const Fp8View,
    up: []u32,
    down: []u32,
    one: Shape,
    width: usize,
    dims: usize,
    lo: usize,
    hi: usize,

    fn run(w: *PackWork) void {
        for (w.lo..w.hi) |i| {
            const v = w.views[i];
            fx.packGateUp(std.heap.page_allocator, w.up[i * w.one.up ..][0..w.one.up], v.gate_w, v.up_w, w.width, w.dims) catch unreachable;
            fx.packOne(w.down[i * w.one.down ..][0..w.one.down], v.down_w, w.dims, w.width);
        }
    }
};

fn packThreaded(views: []const Fp8View, up: []u32, down: []u32, one: Shape, width: usize, dims: usize, n: usize) void {
    const count = views.len;
    const t_n = @max(1, @min(n, threads.max_threads, count));
    const per = (count + t_n - 1) / t_n;
    var works: [threads.max_threads]PackWork = undefined;
    var handles: [threads.max_threads]?std.Thread = @splat(null);
    for (0..t_n) |t| {
        works[t] = .{ .views = views, .up = up, .down = down, .one = one, .width = width, .dims = dims, .lo = @min(count, t * per), .hi = @min(count, (t + 1) * per) };
        handles[t] = std.Thread.spawn(.{}, PackWork.run, .{&works[t]}) catch blk_t: {
            works[t].run();
            break :blk_t null;
        };
    }
    for (handles[0..t_n]) |h| if (h) |th| th.join();
}

fn loadFast(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, own: experts.Experts, dims: usize, width: usize, n: usize) !experts.Owned {
    defer store.release();
    const one = try Shape.of(dims, width);
    const count = own.count;
    if (count == 0) return error.UnexpectedTensor;
    const up_bytes = one.up * 4;
    const down_bytes = one.down * 4;
    const up_total = std.math.mul(usize, count, up_bytes) catch return error.UnexpectedTensor;
    const down_total = std.math.mul(usize, count, down_bytes) catch return error.UnexpectedTensor;

    const use_direct = comptime @hasDecl(std.meta.Child(@TypeOf(store)), "sources");
    const direct = if (use_direct) core.direct_gather.enabled() else false;

    const views = try a.alloc(Fp8View, count);
    defer a.free(views);
    var buf: [512]u8 = undefined;
    for (0..count) |i| {
        const e = own.first + i;
        const gh = if (direct)
            try core.quant.fp8.read(Direct(@TypeOf(store)){ .store = store }, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_proj", .{ prefix, e }), width, dims, .f32, null)
        else
            try core.quant.fp8.read(Ahead(@TypeOf(store)){ .store = store }, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.gate_proj", .{ prefix, e }), width, dims, .f32, null);
        const uh = if (direct)
            try core.quant.fp8.read(Direct(@TypeOf(store)){ .store = store }, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.up_proj", .{ prefix, e }), width, dims, .f32, null)
        else
            try core.quant.fp8.read(Ahead(@TypeOf(store)){ .store = store }, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.up_proj", .{ prefix, e }), width, dims, .f32, null);
        const dh = if (direct)
            try core.quant.fp8.read(Direct(@TypeOf(store)){ .store = store }, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj", .{ prefix, e }), dims, width, .f32, null)
        else
            try core.quant.fp8.read(Ahead(@TypeOf(store)){ .store = store }, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.down_proj", .{ prefix, e }), dims, width, .f32, null);
        views[i] = .{
            .gate_w = gh.weight.bytes,
            .up_w = uh.weight.bytes,
            .down_w = dh.weight.bytes,
            .gate_s = gh.scale_inv.bytes,
            .up_s = uh.scale_inv.bytes,
            .down_s = dh.scale_inv.bytes,
            .gate_s_t = gh.scale_inv,
            .up_s_t = uh.scale_inv,
            .down_s_t = dh.scale_inv,
        };
    }

    var pair = core.direct_gather.Pair.init(a, direct_readers);
    defer pair.deinit();
    var held: [core.direct_gather.max_sources]core.direct_gather.Source = undefined;
    const sources: ?[]core.direct_gather.Source = if (use_direct and direct) store.sources(&held) catch |err| switch (err) {
        error.TooManySources => null,
    } else null;

    const ptrs = try a.alloc(*[]const u8, if (sources != null) 3 * count else 0);
    defer a.free(ptrs);
    if (sources) |src| {
        try pair.read(src, scalePtrs(views, ptrs));
    }

    const up_scale = try a.alloc(f32, count * one.up_scale);
    defer a.free(up_scale);
    const down_scale = try a.alloc(f32, count * one.down_scale);
    defer a.free(down_scale);
    const half_scale = one.up_scale / 2;
    for (views, 0..) |v, i| {
        var gs = v.gate_s_t;
        gs.bytes = v.gate_s;
        var us_t = v.up_s_t;
        us_t.bytes = v.up_s;
        var ds_t = v.down_s_t;
        ds_t.bytes = v.down_s;
        try core.quant.fp8.widen(gs, up_scale[i * one.up_scale ..][0..half_scale], true);
        try core.quant.fp8.widen(us_t, up_scale[i * one.up_scale + half_scale ..][0..half_scale], true);
        try core.quant.fp8.widen(ds_t, down_scale[i * one.down_scale ..][0..one.down_scale], true);
    }

    var up = try cuda.DeviceBuffer.alloc(d, up_total);
    errdefer up.free();
    var down = try cuda.DeviceBuffer.alloc(d, down_total);
    errdefer down.free();

    const chunk = @max(1, @min(count, threads.staging_bytes / (up_bytes + down_bytes)));
    const stage = try store.pinned(d, chunk * (up_bytes + down_bytes));
    if (sources) |src| {
        try pair.read(src, weightPtrs(views[0..@min(chunk, count)], ptrs));
    }

    var lo: usize = 0;
    while (lo < count) : (lo += chunk) {
        const m = @min(chunk, count - lo);
        defer pair.wait() catch {};
        if (sources != null and lo + chunk < count) {
            const ahead = weightPtrs(views[lo + chunk ..][0..@min(chunk, count - lo - chunk)], ptrs);
            try pair.start(sources.?, ahead, null);
        }
        const up_words = std.mem.bytesAsSlice(u32, stage[0 .. m * up_bytes]);
        const down_words: []u32 = @alignCast(std.mem.bytesAsSlice(u32, stage[m * up_bytes ..][0 .. m * down_bytes]));
        packThreaded(views[lo..][0..m], up_words, down_words, one, width, dims, n);
        d.check(d.api.cuMemcpyHtoD_v2(try up.at(lo * up_bytes), stage.ptr, m * up_bytes), "cuMemcpyHtoD pinned fp8 experts") catch |e| return drained(d, e);
        d.check(d.api.cuMemcpyHtoD_v2(try down.at(lo * down_bytes), stage.ptr + m * up_bytes, m * down_bytes), "cuMemcpyHtoD pinned fp8 experts") catch |e| return drained(d, e);
        try pair.wait();
    }

    var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_scale));
    errdefer us.free();
    const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_scale));
    return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = own.count, .first = own.first, .format = .fp8g };
}

/// A rank's EP slice (`own.count` whole experts starting at `own.first`); whole experts preserve 128x128 scale blocks.
pub fn load(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, own: experts.Experts, dims: usize, width: usize) !experts.Owned {
    const S = std.meta.Child(@TypeOf(store));
    if (comptime @hasDecl(S, "pinned") and @hasDecl(S, "hold") and @hasDecl(S, "holdAhead")) {
        const n = try threads.configured();
        if (n > 1 and own.count > 1) return loadFast(a, d, store, prefix, own, dims, width, n);
    }
    defer store.release(); // loadShape's format probe borrowed the first gate weight
    const one = try Shape.of(dims, width);
    if (own.count == 0) return error.UnexpectedTensor;
    const up_total = std.math.mul(usize, own.count, one.up * 4) catch return error.UnexpectedTensor;
    const down_total = std.math.mul(usize, own.count, one.down * 4) catch return error.UnexpectedTensor;
    var up = try cuda.DeviceBuffer.alloc(d, up_total);
    errdefer up.free();
    var down = try cuda.DeviceBuffer.alloc(d, down_total);
    errdefer down.free();
    const up_scale = try a.alloc(f32, own.count * one.up_scale);
    defer a.free(up_scale);
    const down_scale = try a.alloc(f32, own.count * one.down_scale);
    defer a.free(down_scale);
    const up_words = try a.alloc(u32, one.up);
    defer a.free(up_words);
    const down_words = try a.alloc(u32, one.down);
    defer a.free(down_words);
    for (0..own.count) |i| {
        const at: Expert = .{ .up = up_words, .down = down_words, .up_scale = up_scale[i * one.up_scale ..][0..one.up_scale], .down_scale = down_scale[i * one.down_scale ..][0..one.down_scale] };
        try packExpert(a, store, prefix, own.first + i, dims, width, at);
        // a failed wait may leave a copy writing `up` or `down`: drain before the errdefers free them (fromHost)
        up.upload(i * one.up * 4, std.mem.sliceAsBytes(up_words)) catch |e| return drained(d, e);
        down.upload(i * one.down * 4, std.mem.sliceAsBytes(down_words)) catch |e| return drained(d, e);
    }
    var us = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(up_scale));
    errdefer us.free();
    const ds = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(down_scale));
    return .{ .up = up, .down = down, .up_scale = us, .down_scale = ds, .width = width, .dims = dims, .count = own.count, .first = own.first, .format = .fp8g };
}

fn drained(d: *const cuda.Driver, e: anyerror) anyerror {
    cuda.completion.drain(d, .{ .d = d, .handle = null }, "an FP8 expert upload's default stream and context did not drain");
    return e;
}
/// Expert `i` checked and packed as Fp8Experts.packGateUp / packOne lay it out, its scales widened to f32.
pub fn packExpert(a: std.mem.Allocator, store: anytype, prefix: []const u8, i: usize, dims: usize, width: usize, out: Expert) !void {
    defer store.release();
    const one = try Shape.of(dims, width);
    if (out.up.len != one.up or out.down.len != one.down or out.up_scale.len != one.up_scale or out.down_scale.len != one.down_scale) return error.UnexpectedTensor;
    const half = one.up_scale / 2;
    const gate = try part(store, prefix, i, "gate_proj", width, dims, out.up_scale[0..half]);
    const up = try part(store, prefix, i, "up_proj", width, dims, out.up_scale[half..]);
    try fx.packGateUp(a, out.up, gate, up, width, dims);
    fx.packOne(out.down, try part(store, prefix, i, "down_proj", dims, width, out.down_scale), dims, width);
}

/// One projection's E4M3 weight [n, k]; its BF16 weight_scale_inv [n/128, k/128] widened (exactly) into `scale`.
fn part(store: anytype, prefix: []const u8, i: usize, name: []const u8, n: usize, k: usize, scale: []f32) ![]const u8 {
    var buf: [512]u8 = undefined;
    const h = try core.quant.fp8.read(store, try std.fmt.bufPrint(&buf, "{s}.experts.{d}.{s}", .{ prefix, i, name }), n, k, .f32, null);
    try core.quant.fp8.widen(h.scale_inv, scale, true);
    return h.weight.bytes;
}

test {
    _ = @import("cuda_fp8_experts_load_test.zig");
}
