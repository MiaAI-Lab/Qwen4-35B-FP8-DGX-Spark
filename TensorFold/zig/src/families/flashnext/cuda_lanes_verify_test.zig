//! Shared verify dispatch with a recording owner: TP=2 groups go to the ranks, a lone window verifies alone.
const std = @import("std");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const verify = @import("cuda_lanes_verify.zig");
const be = lanes.backend;
const t = std.testing;

/// Each call a pass made: 0 a lone verify, else a shared pass of that many windows (100 + n on the ranks).
const Log = struct {
    calls: [16]usize = undefined,
    n: usize = 0,
    draw_groups: usize = 0,
    fn add(l: *Log, v: usize) void {
        l.calls[l.n] = v;
        l.n += 1;
    }
};

const Owner = struct {
    const Lane = struct { seq: prompt.Seq = undefined, draft: ?mtp.Draft = @as(mtp.Draft, undefined) }; // a set optional: windows() unwraps it
    const Ranks = struct {
        log: *Log,
        pub fn verifyMany(r: *Ranks, comptime Tri: type, _: Tri, seqs: []const *prompt.Seq, ds: []const *mtp.Draft, idss: []const []const u32, _: u64) !void {
            try t.expect(seqs.len == ds.len and seqs.len == idss.len);
            r.log.add(100 + seqs.len);
        }
    };
    const Ops = struct {
        log: *Log,
        pub fn verify(o: Ops, _: *prompt.Seq, _: *mtp.Draft, _: []const u32) !void {
            o.log.add(0);
        }
        pub fn verifyMany(o: Ops, seqs: []const *prompt.Seq, _: []const *mtp.Draft, _: []const []const u32, _: u64) !void {
            o.log.add(seqs.len);
        }
        pub fn drawsMany(o: Ops, _: u64, _: []const *mtp.Draft, _: []const ?mtp.Sampling, _: []const []const u32, _: []const []u32) !void {
            o.log.draw_groups += 1;
        }
        pub fn draws(_: Ops, _: *mtp.Draft, _: anytype, _: []const u32, _: []u32) !void {}
    };
    log: Log = .{},
    lanes_: [4]Lane = .{ .{}, .{}, .{}, .{} },
    streams: [4]lanes.Stream = undefined,
    ranks: ?*Ranks = null,
    logits: struct { ptr: u64 = 0x1000 } = .{},

    pub fn lane(o: *Owner, s: *lanes.Stream) !*Lane {
        for (&o.streams, 0..) |*x, i| if (x == s) return &o.lanes_[i];
        return error.UnknownStream;
    }
    pub fn tri(_: *Owner) u8 {
        return 0;
    }
    pub fn ops(o: *Owner) Ops {
        return .{ .log = &o.log };
    }
};

fn run(o: *Owner, rows: []const usize, cap: usize) !void {
    var wins: [4]be.Window = undefined;
    var out: [4]be.Verified = undefined;
    var sampled: [4][mtp.max_rows]u32 = undefined;
    var drafted: [4]usize = undefined;
    var row_ids: [4][mtp.max_rows]u32 = undefined;
    for (rows, 0..) |r, i| {
        o.streams[i].sampling = null;
        wins[i] = .{ .stream = &o.streams[i], .pending = 0, .held = @intCast(r - 1), .tokens = &.{}, .parents = null, .positions = &.{} };
        out[i] = .{ .sampled = &sampled[i], .drafts = &.{} };
        drafted[i] = i;
        row_ids[i] = @splat(1);
    }
    o.log = .{};
    try verify.windows(o, wins[0..rows.len], out[0..rows.len], drafted[0..rows.len], row_ids[0..rows.len], cap);
}

test "shared verify dispatch: at TP=2 a group goes to the ranks, a lone window and a split group verify alone" {
    var log: Log = .{};
    var ranks: Owner.Ranks = .{ .log = &log };
    var o: Owner = .{};
    o.ranks = &ranks;
    try run(&o, &.{ 2, 3, 2 }, 64);
    try t.expectEqual(@as(usize, 1), log.n);
    try t.expectEqual(@as(usize, 103), log.calls[0]);
    try t.expectEqual(@as(usize, 0), o.log.n);
    try t.expectEqual(@as(usize, 1), o.log.draw_groups);
    log = .{};
    try run(&o, &.{4}, 64);
    try t.expectEqual(@as(usize, 0), log.n);
    try t.expectEqualSlices(usize, &.{0}, o.log.calls[0..o.log.n]);
    // a cap of 4 rows splits two 3-row windows into two lone verifies
    try run(&o, &.{ 3, 3 }, 4);
    try t.expectEqual(@as(usize, 0), log.n);
    try t.expectEqualSlices(usize, &.{ 0, 0 }, o.log.calls[0..o.log.n]);
    // one rank: the shared pass stays on this engine
    o.ranks = null;
    try run(&o, &.{ 2, 3, 2 }, 64);
    try t.expectEqualSlices(usize, &.{3}, o.log.calls[0..o.log.n]);
    try t.expectEqual(@as(usize, 1), o.log.draw_groups);
}

test "logprobs gating: leaves copy_lane_logits=false and head_reduce active when off, forces head_reduce=0 when requested" {
    const RecOwner = struct {
        const Lane = struct { seq: prompt.Seq = undefined, draft: ?mtp.Draft = @as(mtp.Draft, undefined) };
        const Ranks = struct {
            last_copy: bool = true,
            last_reduce: u8 = 0xff,
            pub fn verifyManyReduce(r: *Ranks, comptime Tri: type, _: Tri, _: []const *prompt.Seq, _: []const *mtp.Draft, _: []const []const u32, _: u64, copy_lane: bool, head_reduce: u8) !void {
                r.last_copy = copy_lane;
                r.last_reduce = head_reduce;
            }
        };
        const HeadStub = struct { draw_batch: struct { on: bool } = .{ .on = true } };
        const Ops = struct {
            h: *const HeadStub,
            pub fn verify(_: Ops, _: *prompt.Seq, _: *mtp.Draft, _: []const u32) !void {}
            pub fn verifyManyMode(_: Ops, _: []const *prompt.Seq, _: []const *mtp.Draft, _: []const []const u32, _: u64, _: bool) !void {}
            pub fn drawsMany(_: Ops, _: u64, _: []const *mtp.Draft, _: []const ?mtp.Sampling, _: []const []const u32, _: []const []u32) !void {}
            pub fn drawsManyReduced(_: Ops, _: u64, _: []const *mtp.Draft, _: []const ?mtp.Sampling, _: []const []const u32, _: []const []u32) !void {}
            pub fn draws(_: Ops, _: *mtp.Draft, _: anytype, _: []const u32, _: []u32) !void {}
        };
        head_stub: HeadStub = .{},
        engine: struct { head_q: struct { n: usize } } = .{ .head_q = .{ .n = 124160 } },
        lanes_: [2]Lane = .{ .{}, .{} },
        streams: [2]lanes.Stream = undefined,
        ranks: ?*Ranks = null,
        logits: struct { ptr: u64 = 0x1000 } = .{},
        pub fn lane(o: *@This(), s: *lanes.Stream) !*Lane {
            for (&o.streams, 0..) |*x, i| if (x == s) return &o.lanes_[i];
            return error.UnknownStream;
        }
        pub fn tri(_: *@This()) u8 {
            return 0;
        }
        pub fn ops(o: *@This()) Ops {
            return .{ .h = &o.head_stub };
        }
    };
    var rk: RecOwner.Ranks = .{};
    var o: RecOwner = .{ .ranks = &rk };
    var wins: [2]be.Window = undefined;
    var out: [2]be.Verified = undefined;
    var sampled: [2][mtp.max_rows]u32 = undefined;
    var row_ids: [2][mtp.max_rows]u32 = .{ @splat(1), @splat(1) };
    const drafted = [_]usize{ 0, 1 };
    for (0..2) |i| {
        o.streams[i].sampling = null;
        o.streams[i].logprobs = null;
        wins[i] = .{ .stream = &o.streams[i], .pending = 0, .held = 1, .tokens = &.{}, .parents = null, .positions = &.{} };
        out[i] = .{ .sampled = &sampled[i], .drafts = &.{} };
    }
    try verify.windows(&o, &wins, &out, &drafted, &row_ids, 64);
    try t.expectEqual(false, rk.last_copy);
    try t.expectEqual(@as(u8, 1), rk.last_reduce);

    var lp_rows: [2]lanes.logprob.Row = undefined;
    o.streams[1].logprobs = 5;
    out[1].rows = &lp_rows;
    try verify.windows(&o, &wins, &out, &drafted, &row_ids, 64);
    try t.expectEqual(false, rk.last_copy); // device_lanes / batched fast path preserved
    try t.expectEqual(@as(u8, 0), rk.last_reduce); // full logits retained for logprobs
}
