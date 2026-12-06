//! The window graphs' cache on a driver that counts calls: replays, updates in place, new executables on new launches.
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const abi = cuda.abi;
const wg = @import("cuda_window_graph.zig");
const parts = @import("cuda_batch_state.zig");

const Fake = struct {
    var capturing = false;
    var records: usize = 0;
    var instantiates: usize = 0;
    var updates: usize = 0;
    var launches: usize = 0;
    var eager: usize = 0;
    var destroyed: usize = 0;
    var verdict: abi.ExecUpdateResult = .success;
    var current: [2]u64 = .{ 0, 0 };
    var graphs: [16][2]u64 = @splat(.{ 0, 0 });
    var execs: [16][2]u64 = @splat(.{ 0, 0 });
    var out: [16][2]u64 = undefined;
    var emitted: usize = 0;

    fn reset() void {
        capturing = false;
        records = 0;
        instantiates = 0;
        updates = 0;
        launches = 0;
        eager = 0;
        destroyed = 0;
        verdict = .success;
        current = .{ 0, 0 };
        graphs = @splat(.{ 0, 0 });
        execs = @splat(.{ 0, 0 });
        emitted = 0;
    }

    fn install(d: *cuda.Driver) void {
        d.api.cuStreamBeginCapture_v2 = begin;
        d.api.cuStreamEndCapture = end;
        d.api.cuStreamIsCapturing = status;
        d.api.cuGraphInstantiateWithFlags = instantiate;
        d.api.cuGraphExecUpdate_v2 = update;
        d.api.cuGraphDestroy = graphDestroy;
        d.api.cuGraphUpload = upload;
        d.api.cuGraphLaunch = launch;
        d.api.cuGraphExecDestroy = execDestroy;
    }

    fn emit(payload: [2]u64) void {
        std.debug.assert(emitted < out.len);
        out[emitted] = payload;
        emitted += 1;
    }

    fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
        capturing = true;
        return 0;
    }
    fn end(_: abi.Stream, out_graph: *abi.Graph) callconv(.c) abi.Result {
        capturing = false;
        records += 1;
        out_graph.* = @ptrFromInt(1);
        graphs[@intFromPtr(out_graph.*)] = current;
        return 0;
    }
    fn status(_: abi.Stream, s: *abi.CaptureStatus) callconv(.c) abi.Result {
        s.* = if (capturing) .active else .none;
        return 0;
    }
    fn instantiate(e: *abi.GraphExec, graph: abi.Graph, _: u64) callconv(.c) abi.Result {
        instantiates += 1;
        e.* = @ptrFromInt(instantiates);
        execs[@intFromPtr(e.*)] = graphs[@intFromPtr(graph)];
        return 0;
    }
    fn update(exec: abi.GraphExec, graph: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) abi.Result {
        updates += 1;
        execs[@intFromPtr(exec)] = graphs[@intFromPtr(graph)];
        info.result = verdict;
        return if (verdict == .success) 0 else 910; // CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE
    }
    fn graphDestroy(_: abi.Graph) callconv(.c) abi.Result {
        return 0;
    }
    fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        return 0;
    }
    fn launch(exec: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        launches += 1;
        emit(execs[@intFromPtr(exec)]);
        return 0;
    }
    fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
        destroyed += 1;
        return 0;
    }
};

/// A pass whose argument pair is kept in its graph; eager runs emit it directly.
const Pass = struct {
    payload: [2]u64 = .{ 0, 0 },
    pub fn run(p: Pass) !void {
        Fake.current = p.payload;
        if (!Fake.capturing) {
            Fake.eager += 1;
            Fake.emit(p.payload);
        }
    }
};

/// A window of `rows` rows whose kernels launch as `shape` says, at the host values `moving` hashes.
fn key(moving: u64, rows: u32, shape: u64) wg.Key {
    return .{ .rows = rows, .shape = shape, .moving = moving };
}

/// After one more run: these counts of recordings, instantiations, updates, eager runs and graph launches.
fn expectAfter(c: *wg.Cache(wg.Key), stream: cuda.Stream, k: wg.Key, counts: [5]usize) !void {
    try c.run(t.allocator, stream, k, Pass{});
    try t.expectEqual(counts, [5]usize{ Fake.records, Fake.instantiates, Fake.updates, Fake.eager, Fake.launches });
}

test "window graphs: a held graph takes a new length or sequence in place; new launches get a new executable" {
    Fake.reset();
    var d: cuda.Driver = undefined;
    Fake.install(&d);
    const previous = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
    defer cuda.copy_source.setCurrent(previous);
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var c: wg.Cache(wg.Key) = .{};

    try expectAfter(&c, stream, key(1, 3, 7), .{ 0, 0, 0, 1, 0 }); // a new slot runs eagerly once
    try expectAfter(&c, stream, key(1, 3, 7), .{ 1, 1, 0, 1, 1 }); // then is captured
    try expectAfter(&c, stream, key(1, 3, 7), .{ 1, 1, 0, 1, 2 }); // and replayed
    try expectAfter(&c, stream, key(2, 3, 7), .{ 2, 1, 1, 1, 3 }); // new values (a length, a request, a lane): updated
    try expectAfter(&c, stream, key(3, 3, 7), .{ 3, 1, 2, 1, 4 });
    try expectAfter(&c, stream, key(3, 3, 7), .{ 3, 1, 2, 1, 5 });
    Fake.verdict = .topology_changed;
    try expectAfter(&c, stream, key(4, 3, 7), .{ 4, 2, 3, 1, 6 }); // other launches: a new executable, the old freed
    try t.expectEqual(@as(usize, 1), Fake.destroyed);
    Fake.verdict = .success;
    try expectAfter(&c, stream, key(4, 3, 7), .{ 4, 2, 3, 1, 7 });
    try expectAfter(&c, stream, key(4, 4, 7), .{ 4, 2, 3, 2, 7 }); // another row count is another slot
    try expectAfter(&c, stream, key(4, 3, 8), .{ 4, 2, 3, 3, 7 }); // and another shape
    try t.expectEqual([4]u64{ 10, 1, 3, 3 }, [4]u64{ c.calls, c.captures, c.updates, c.replays });
    c.clear(t.allocator);
    try t.expectEqual(@as(usize, 2), Fake.destroyed);
}

const Buf = struct { ptr: u64 };
const Pg = @import("cuda_glue.zig").Pg;
const Seq = struct {
    gen: u64,
    cap: usize = 262144,
    conv: [linear_n]Buf = @splat(.{ .ptr = 0 }),
    state: [linear_n]Buf = @splat(.{ .ptr = 0 }),
    kc: [attn_n]Buf = @splat(.{ .ptr = 0 }),
    vc: [attn_n]Buf = @splat(.{ .ptr = 0 }),
    ikc: [attn_n]Buf = @splat(.{ .ptr = 0 }),
    pooled: [attn_n]Buf = @splat(.{ .ptr = 0 }),
    tail: Buf = .{ .ptr = 0 },
    pg: Pg = .{},

    /// A sequence whose buffers start at `base`, each the next 64 KiB.
    fn at(gen: u64, base: u64) Seq {
        var q: Seq = .{ .gen = gen };
        var a = base;
        inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
            for (&@field(q, f)) |*b| {
                b.ptr = a;
                a += 0x10000;
            }
        }
        q.tail.ptr = a;
        return q;
    }
};
const linear_n = @import("cuda_prompt_wt.zig").linear_n;
const attn_n = @import("cuda_prompt_wt.zig").attn_n;

fn windowKey(seq: Seq, pos0: usize, rows: usize, hooks: parts.Hooks) wg.Key {
    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 64;
    return .init(seq, pos0, rows, &s, 0x5000, 0x4000, hooks);
}

test "window graph keys: a length, a request or a lane moves in place; the score grid and outputs are slots" {
    const lane0: Seq = .at(1, 0x1000_0000);
    const lane1: Seq = .at(2, 0x2000_0000);
    const hooks: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .host_logits = false };
    const base = windowKey(lane0, 9000, 3, hooks);
    const same = [_]wg.Key{
        windowKey(lane0, 9000 + 4096, 3, hooks), // crosses a 16-tile score-grid bucket seam
        windowKey(lane1, 9000, 3, hooks), // the next request, on another lane's buffers
        windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x7000, .host_logits = false }),
    };
    try t.expectEqual(base, windowKey(lane0, 9000 + 256, 3, hooks)); // within 16-tile bucket: 0 recapture!
    for (same) |k| {
        try t.expect(!std.meta.eql(k, base));
        try t.expectEqual(wg.slotOf(base), wg.slotOf(k));
    }
    try t.expectEqual(base, windowKey(lane0, 9000, 3, hooks));
    const other = [_]wg.Key{
        windowKey(lane0, 100, 3, hooks), // no score grid yet: other kernels
        windowKey(lane0, 9000, 4, hooks),
        windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .streams = 0x8000, .host_logits = false }),
        windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .host_logits = false, .prompt = true }),
    };
    for (other) |k| try t.expect(!std.meta.eql(wg.slotOf(base), wg.slotOf(k)));
    var kept: parts.Keep = .{};
    kept.layers[0].proj = 0x9000;
    const with_keep = windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .keep = &kept, .host_logits = false });
    try t.expect(!std.meta.eql(wg.slotOf(base), wg.slotOf(with_keep)));
    kept.layers[0].proj = 0xa000;
    try t.expectEqual(wg.slotOf(with_keep), wg.slotOf(windowKey(lane0, 9000, 3, .{ .logits = .all, .logits_out = 0x6000, .keep = &kept, .host_logits = false })));
}

const hooks0: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .host_logits = false };

/// The key's value of `seq` after `f` moved one of its buffers: another key, the same slot.
fn expectMoves(seq: Seq, comptime f: []const u8, i: usize) !void {
    const base = windowKey(seq, 9000, 3, hooks0);
    var moved = seq;
    if (comptime std.mem.eql(u8, f, "tail")) moved.tail.ptr += 0x100 else @field(moved, f)[i].ptr += 0x100;
    const k = windowKey(moved, 9000, 3, hooks0);
    try t.expect(!std.meta.eql(k, base));
    try t.expectEqual(wg.slotOf(base), wg.slotOf(k));
}

test "window graph keys: any layer's state, conv window or cache at a new address is a new key on the same slot" {
    const q: Seq = .at(7, 0x1000_0000);
    for (0..linear_n) |i| {
        try expectMoves(q, "state", i);
        try expectMoves(q, "conv", i);
    }
    for (0..attn_n) |i| {
        inline for (.{ "kc", "vc", "ikc", "pooled" }) |f| try expectMoves(q, f, i);
    }
    try expectMoves(q, "tail", 0);
    var paged = q;
    paged.pg = .{ .pt = 0x7000_0000, .ps = 4, .ptok = 256 };
    try t.expect(!std.meta.eql(windowKey(q, 9000, 3, hooks0), windowKey(paged, 9000, 3, hooks0)));
}

test "window graph keys: equal tables give equal keys; a kept window's swapped states another, swapped back the first" {
    const a: Seq = .at(7, 0x1000_0000);
    var b: Seq = .at(7, 0x1000_0000);
    try t.expectEqual(windowKey(a, 9000, 3, hooks0), windowKey(b, 9000, 3, hooks0));
    // the states and a draft's spares trade places (Draft.settle), all layers at once
    var spare: [linear_n]Buf = undefined;
    for (&spare, 0..) |*x, i| x.ptr = 0x3000_0000 + i * 0x10000;
    for (&b.state, &spare) |*x, *y| std.mem.swap(Buf, x, y);
    const swapped = windowKey(b, 9000, 3, hooks0);
    try t.expect(!std.meta.eql(windowKey(a, 9000, 3, hooks0), swapped));
    for (&b.state, &spare) |*x, *y| std.mem.swap(Buf, x, y);
    try t.expectEqual(windowKey(a, 9000, 3, hooks0), windowKey(b, 9000, 3, hooks0));
}

const SettleOutcome = struct {
    args: [6][2]u64,
    tokens: [18]u32,
    kept: [6]usize,
    counts: [4]u64, // calls, captures, replays, updates
    fake: [5]usize,
    held: usize,
};

/// Six whole-window accepts: each direction repeats after one intervening settle of the other direction.
fn runSettles() !SettleOutcome {
    const accept = @import("lanes").accept;
    Fake.reset();
    var d: cuda.Driver = undefined;
    Fake.install(&d);
    const previous = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
    defer cuda.copy_source.setCurrent(previous);
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var c: wg.Cache(wg.Key) = .{};
    defer c.clear(t.allocator);
    var q: Seq = .at(7, 0x1000_0000);
    var spare: [linear_n]Buf = undefined;
    for (&spare, 0..) |*x, i| x.ptr = 0x3000_0000 + i * 0x10000;
    var out: SettleOutcome = undefined;
    var keys: [2]?wg.Key = .{ null, null };
    for (0..6) |round| {
        var keep: parts.Keep = .{};
        keep.layers[0].state_out = spare[0].ptr;
        const hooks: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .keep = &keep, .host_logits = false };
        const k = windowKey(q, 9000, 3, hooks);
        const parity = round % 2;
        if (keys[parity]) |old| try t.expectEqual(old, k) else keys[parity] = k;
        const payload = [2]u64{ q.state[0].ptr, spare[0].ptr };
        try c.run(t.allocator, stream, k, Pass{ .payload = payload });
        const base: u32 = @intCast(40 + 3 * round);
        const drafts = [3]u32{ base, base + 1, base + 2 };
        const picks = [3]u32{ base + 1, base + 2, base + 3 };
        const parents = try accept.rowParents(t.allocator, 3, null);
        defer t.allocator.free(parents);
        const path = try accept.acceptPath(t.allocator, &drafts, parents, &picks);
        defer t.allocator.free(path);
        out.kept[round] = path.len;
        var emitted: usize = 0;
        for (path[1..]) |row| {
            out.tokens[3 * round + emitted] = accept.targetPick(&picks, parents, row);
            emitted += 1;
        }
        out.tokens[3 * round + emitted] = picks[path[path.len - 1]];
        out.args[round] = Fake.out[round];
        for (&q.state, &spare) |*a, *b| std.mem.swap(Buf, a, b);
    }
    out.counts = .{ c.calls, c.captures, c.replays, c.updates };
    out.fake = .{ Fake.records, Fake.instantiates, Fake.updates, Fake.eager, Fake.launches };
    out.held = c.map.count();
    return out;
}

test "window graph parity: both settle directions replay identical payload bytes, tokens and full accepts" {
    const env = @import("sys").env;
    const name = "TF_FLASHNEXT_WINDOW_GRAPH_PARITY";
    _ = env.unsetenv(name);
    defer _ = env.unsetenv(name);
    try t.expect(wg.retainSettleGraphs());
    try t.expectEqual(@as(c_int, 0), env.setenv(name, "0", 1));
    try t.expect(!wg.retainSettleGraphs());
    const off = try runSettles();
    try t.expectEqual([4]u64{ 6, 1, 0, 4 }, off.counts);
    try t.expectEqual([5]usize{ 5, 1, 4, 1, 5 }, off.fake);
    try t.expectEqual(@as(usize, 1), off.held);

    try t.expectEqual(@as(c_int, 0), env.setenv(name, "1", 1));
    try t.expect(wg.retainSettleGraphs());
    const on = try runSettles();
    try t.expectEqual([4]u64{ 6, 2, 2, 0 }, on.counts);
    try t.expectEqual([5]usize{ 2, 2, 0, 2, 4 }, on.fake);
    try t.expectEqual(@as(usize, 2), on.held);

    try t.expectEqualSlices(u8, std.mem.asBytes(&off.args), std.mem.asBytes(&on.args));
    try t.expectEqualSlices(u32, &off.tokens, &on.tokens);
    try t.expectEqualSlices(usize, &off.kept, &on.kept);
    for (off.tokens, 0..) |token, i| try t.expectEqual(@as(u32, @intCast(41 + i)), token);
    for (off.kept) |kept| try t.expectEqual(@as(usize, 3), kept);
    for (1..6) |i| try t.expect(!std.meta.eql(off.args[i - 1], off.args[i]));
    var off_hash: [32]u8 = undefined;
    var on_hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.asBytes(&off.tokens), &off_hash, .{});
    std.crypto.hash.sha2.Sha256.hash(std.mem.asBytes(&on.tokens), &on_hash, .{});
    try t.expectEqualSlices(u8, &off_hash, &on_hash);
}

var history: [2]i64 = .{ 0, 0 };

/// A shared pass's lane over device buffers at `seq`'s addresses (a fake driver: nothing is called).
fn laneOf(d: *const cuda.Driver, seq: *const Seq, bufs: *[2 * linear_n + 4 * attn_n]cuda.DeviceBuffer) parts.Lane {
    var n: usize = 0;
    inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
        for (@field(seq, f)) |b| {
            bufs[n] = .{ .d = d, .ptr = b.ptr, .len = 0, .borrowed = true };
            n += 1;
        }
    }
    const tail: cuda.DeviceBuffer = .{ .d = d, .ptr = seq.tail.ptr, .len = 0, .borrowed = true };
    const l, const s, const kv = .{ linear_n, 2 * linear_n, 2 * linear_n + attn_n };
    return .{ .seq = .{ .gen = seq.gen, .conv = bufs[0..l], .state = bufs[l..s], .kc = bufs[s..kv], .vc = bufs[kv..][0..attn_n], .ikc = bufs[kv + attn_n ..][0..attn_n], .pooled = bufs[kv + 2 * attn_n ..][0..attn_n], .tail = tail, .history = &history, .cap = seq.cap, .scores = 0, .pg = seq.pg }, .pos = 9000, .rows = 3 };
}

fn sharedKey(lanes: []const parts.Lane) wg.SharedKey {
    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 64;
    return .init(lanes, &s, 0x5000, 0x4000, 0x6000, false);
}

test "shared window keys: any lane's layer at a new address is a new key on the same slot; equal tables equal keys" {
    var d: cuda.Driver = undefined;
    const q0: Seq = .at(1, 0x1000_0000);
    const q1: Seq = .at(2, 0x2000_0000);
    var b0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var b1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var lanes = [_]parts.Lane{ laneOf(&d, &q0, &b0), laneOf(&d, &q1, &b1) };
    const base = sharedKey(&lanes);
    var c0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var c1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    try t.expectEqual(base, sharedKey(&[_]parts.Lane{ laneOf(&d, &q0, &c0), laneOf(&d, &q1, &c1) }));
    for ([_]*[2 * linear_n + 4 * attn_n]cuda.DeviceBuffer{ &b0, &b1 }) |bufs| {
        for (bufs) |*b| {
            b.ptr += 0x100;
            const k = sharedKey(&lanes);
            b.ptr -= 0x100;
            try t.expect(!std.meta.eql(k, base));
            try t.expectEqual(wg.slotOf(base), wg.slotOf(k));
        }
    }
    try t.expectEqual(base, sharedKey(&lanes));
}

test "shared window keys: canonical device_lanes ignores per-lane row permutations and buffer addresses" {
    var d: cuda.Driver = undefined;
    const q0: Seq = .at(1, 0x1000_0000);
    const q1: Seq = .at(2, 0x2000_0000);
    var b0: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var b1: [2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 64;
    s.lanes_tab = 0x7000;
    s.gdn_lanes_tab = 0x8000;
    var l0 = laneOf(&d, &q0, &b0);
    var l1 = laneOf(&d, &q1, &b1);
    l0.pos = 100;
    l1.pos = 100;
    l0.rows = 2;
    l1.rows = 4;
    const k_a = wg.SharedKey.init(&[_]parts.Lane{ l0, l1 }, &s, 0x5000, 0x4000, 0x6000, true);
    // Permute per-lane rows (2,4) -> (3,3) with same total_rows=6 and same widest bucket (4), and shift buffer address:
    l0.rows = 3;
    l1.rows = 3;
    b0[0].ptr += 0x1000;
    const k_b = wg.SharedKey.init(&[_]parts.Lane{ l0, l1 }, &s, 0x5000, 0x4000, 0x6000, true);
    try t.expectEqual(k_a, k_b);
    // Toggling any_streams must separate shape slots so fn_scatter_lane_streams is never skipped on replay.
    l0.streams = 0x9000;
    const k_streams = wg.SharedKey.init(&[_]parts.Lane{ l0, l1 }, &s, 0x5000, 0x4000, 0x6000, true);
    try t.expect(!std.meta.eql(wg.slotOf(k_a), wg.slotOf(k_streams)));
    l0.streams = 0;
    // With external drafter taps active (G1), device_lanes stays enabled and hashes tap plan + ring_rows.
    const taps = @import("cuda_batch_taps.zig");
    const saved_plan = taps.plan;
    defer taps.plan = saved_plan;
    taps.plan = .{ .layers = .{ 4, 12, 20, 28, 36, 0, 0, 0 }, .n = 5, .ring_rows = 4480, .mode = .mixed };
    const k_tap_a = wg.SharedKey.init(&[_]parts.Lane{ l0, l1 }, &s, 0x5000, 0x4000, 0x6000, true);
    try t.expect(!std.meta.eql(wg.slotOf(k_a), wg.slotOf(k_tap_a)));
    l0.rows = 2;
    l1.rows = 4;
    const k_tap_b = wg.SharedKey.init(&[_]parts.Lane{ l0, l1 }, &s, 0x5000, 0x4000, 0x6000, true);
    try t.expectEqual(k_tap_a, k_tap_b);
    s.lanes_tab = 0x7100;
    const k_tap_moved = wg.SharedKey.init(&[_]parts.Lane{ l0, l1 }, &s, 0x5000, 0x4000, 0x6000, true);
    try t.expect(!std.meta.eql(k_tap_b, k_tap_moved));
    try t.expectEqual(wg.slotOf(k_tap_b), wg.slotOf(k_tap_moved));
}

test "shared window graph gate: activates for normal untaught=false 2..16-lane DFlash2 verify batches and respects TF_FLASHNEXT_SHARED_GRAPH" {
    const env = @import("sys").env;
    const pocket = @import("cuda_pocket.zig");
    const taps = @import("cuda_batch_taps.zig");
    const shared_var = "TF_FLASHNEXT_SHARED_GRAPH";
    const win_var = "TF_FLASHNEXT_WINDOW_GRAPH";
    _ = env.unsetenv(shared_var);
    _ = env.unsetenv(win_var);
    defer {
        _ = env.unsetenv(shared_var);
        _ = env.unsetenv(win_var);
    }

    // Normal serving leaves Seq.untaught = false, so pocket.reads() returns .all even when no pocket is loaded.
    var untaught: [128]bool = @splat(false);
    var scales: [128]f32 = @splat(0);
    try t.expectEqual(pocket.Reads.all, pocket.reads(untaught[0..64], scales[0..64]));
    try t.expect(wg.sharedEnabled());
    // Normal no-pocket batch (reads == .all, taught_rows == 0, has_pocket == false) unlocks SharedKey graphs.
    try t.expect(wg.canUseShared(0, false, false, false, true));
    try t.expect(wg.canUseShared(0, false, false, true, true));
    // Active pocket, mixed taught row scales, media, TP off, or env toggles cleanly block capture.
    try t.expect(!wg.canUseShared(0, true, false, false, true));
    try t.expect(!wg.canUseShared(0x1000, false, false, false, true));
    try t.expect(!wg.canUseShared(0x1000, true, false, false, true));
    try t.expect(!wg.canUseShared(0, false, true, false, true));
    try t.expect(!wg.canUseShared(0, false, false, true, false));

    try t.expectEqual(@as(c_int, 0), env.setenv(shared_var, "0", 1));
    try t.expect(!wg.sharedEnabled());
    try t.expect(!wg.canUseShared(0, false, false, false, true));
    try t.expectEqual(@as(c_int, 0), env.setenv(shared_var, "1", 1));
    try t.expect(wg.sharedEnabled());
    try t.expect(wg.canUseShared(0, false, false, false, true));
    try t.expectEqual(@as(c_int, 0), env.setenv(win_var, "0", 1));
    try t.expect(!wg.canUseShared(0, false, false, false, true));
    _ = env.unsetenv(win_var);

    // Mixed untaught=true/false with no loaded pocket still has taught_rows=0, has_pocket=false -> graphable.
    untaught[0] = true;
    try t.expectEqual(pocket.Reads.some, pocket.reads(untaught[0..16], scales[0..16]));
    try t.expect(wg.canUseShared(0, false, false, false, true));
    // With a loaded pocket, all-untaught uses e.shipped() (has_pocket=false) -> graphable; .all/.some -> eager.
    @memset(untaught[0..16], true);
    try t.expectEqual(pocket.Reads.none, pocket.reads(untaught[0..16], scales[0..16]));
    try t.expect(wg.canUseShared(0, false, false, false, true));

    // Verify Cache(SharedKey) captures and replays with canonical device_lanes across 2, 4, 8, and 16-lane DFlash2 batches.
    const saved_plan = taps.plan;
    defer taps.plan = saved_plan;
    taps.plan = .{ .layers = .{ 4, 12, 20, 28, 36, 0, 0, 0 }, .n = 5, .ring_rows = 4480, .mode = .mixed };

    Fake.reset();
    var d: cuda.Driver = undefined;
    Fake.install(&d);
    const previous = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x3254));
    defer cuda.copy_source.setCurrent(previous);
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var cache: wg.Cache(wg.SharedKey) = .{};
    defer cache.clear(t.allocator);

    var seqs: [16]Seq = undefined;
    var bufs: [16][2 * linear_n + 4 * attn_n]cuda.DeviceBuffer = undefined;
    var lanes_arr: [16]parts.Lane = undefined;
    for (0..16) |i| {
        seqs[i] = .at(i + 1, 0x1000_0000 + @as(u64, i) * 0x0100_0000);
        lanes_arr[i] = laneOf(&d, &seqs[i], &bufs[i]);
        lanes_arr[i].pos = 128 + i * 7;
        lanes_arr[i].rows = 4; // normal DFlash2 non-logprob verify rows (logits=0)
    }
    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 128;
    s.lanes_tab = 0x7000;
    s.gdn_lanes_tab = 0x8000;

    for ([_]usize{ 2, 4, 8, 16 }) |n_lanes| {
        const active = lanes_arr[0..n_lanes];
        const k1 = wg.SharedKey.initReduce(active, &s, 0x5000, 0x4000, 0x6000, true, 0);
        // 1st call warms eagerly, 2nd captures+launches, 3rd replays even after permuting rows within same widest bucket & shifting ptrs.
        try cache.run(t.allocator, stream, k1, Pass{ .payload = .{ n_lanes, 1 } });
        try cache.run(t.allocator, stream, k1, Pass{ .payload = .{ n_lanes, 2 } });
        // Verify widest_b=4 bucket permutation (2,4) vs (3,3) + buffer ptr shift stays on identical canonical SharedKey.
        active[0].rows = 2;
        active[1].rows = 4;
        const k_perm_a = wg.SharedKey.initReduce(active, &s, 0x5000, 0x4000, 0x6000, true, 0);
        active[0].rows = 3;
        active[1].rows = 3;
        bufs[0][0].ptr += 0x1000;
        const k_perm_b = wg.SharedKey.initReduce(active, &s, 0x5000, 0x4000, 0x6000, true, 0);
        try t.expectEqual(k_perm_a, k_perm_b);
        bufs[0][0].ptr -= 0x1000;
        active[0].rows = 4;
        active[1].rows = 4;
        bufs[0][0].ptr += 0x2000;
        const k3 = wg.SharedKey.initReduce(active, &s, 0x5000, 0x4000, 0x6000, true, 0);
        bufs[0][0].ptr -= 0x2000;
        try t.expectEqual(k1, k3);
        try cache.run(t.allocator, stream, k3, Pass{ .payload = .{ n_lanes, 3 } });
    }
    try t.expectEqual([4]u64{ 12, 4, 4, 0 }, [4]u64{ cache.calls, cache.captures, cache.replays, cache.updates });
}
