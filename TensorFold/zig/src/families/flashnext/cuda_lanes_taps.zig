//! The lane backend's side of an external drafter: the tap plan, each lane's ring, and the features it reads.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const wt = @import("cuda_prompt_wt.zig");
const taps = @import("cuda_batch_taps.zig");
const be = lanes.backend;

/// Rows a verify or a round writes past what the drafter's window keeps (its absorbs come every round).
const slack: usize = 128;

/// The ring's rows for prompt passes of `chunk` rows: a whole pass, or the drafter's 2,048-row window, and the slack.
pub fn ringRows(chunk: usize) usize {
    return @max(chunk, 2048) + slack;
}

pub fn Taps(comptime Cuda: type) type {
    return struct {
        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        /// The drafter's layers, told before any stream opens; each pass then fills the rings.
        pub fn prepare(ptr: *anyopaque, layers: []const u32) anyerror!void {
            const self = of(ptr);
            if (self.lanes.count() != 0) return error.TapsAfterStreams;
            if (self.ranks != null or self.head == null) return error.FlashNextDrafterNeedsOneRankAndHead;
            if (@import("cuda_round_graph.zig").enabled()) return error.DecodeGraphWithDrafter;
            var plan: taps.Plan = .{ .ring_rows = ringRows(self.engine.chunk) };
            if (layers.len == 0 or layers.len > plan.layers.len) return error.BadTap;
            // a tap is read at the next layer's read-out: the last layer has none, and layer 1's holds the n-gram rows
            for (layers) |t| if (t + 1 >= wt.layers_n or t + 1 == wt.ple_layer) return error.BadTap;
            @memcpy(plan.layers[0..layers.len], layers);
            plan.n = layers.len;
            plan.mode = std.enums.fromInt(taps.Mode, try @import("sys").environment.read(usize, "TF_FLASHNEXT_TAP", @intFromEnum(taps.Mode.mixed))) orelse return error.BadTap;
            taps.plan = plan;
            std.log.info("flashnext: a drafter taps {d} layers ({s} of the streams), {d} ring rows a stream", .{ plan.n, @tagName(plan.mode), plan.ring_rows });
        }

        /// A new lane's ring, when a drafter taps.
        pub fn attach(self: *Cuda, l: anytype) !void {
            if (!taps.on()) return;
            var ring = try cuda.DeviceBuffer.alloc(self.engine.driver, taps.plan.ring_rows * taps.plan.rowBytes());
            errdefer ring.free();
            try taps.bind(l.seq.gen, ring.ptr);
            l.taps = ring;
        }

        pub fn detach(l: anytype) void {
            if (l.taps) |*ring| {
                taps.unbind(l.seq.gen);
                ring.free();
            }
            l.taps = null;
        }

        /// A wholly kept window stays open until the head's next draft settles it; with a drafter outside, here.
        pub fn settle(self: *Cuda, l: anytype) !void {
            if (!taps.on()) return;
            const d = &l.draft.?;
            if (d.open) try self.ops().rollback(&l.seq, d, d.rows);
        }

        fn rows(self: *Cuda, l: anytype, start: u64, count: u32) !be.Features {
            _ = self;
            const ring = l.taps orelse return error.NoTaps;
            return .{ .buffer = ring.ptr, .offset = start, .rows = count, .row_bytes = @intCast(taps.plan.rowBytes()), .space = .device, .dtype = .bf16 };
        }

        /// Rows [start, start + count) of the stream's ring: its `offset` is the first row's position.
        pub fn features(ptr: *anyopaque, s: *lanes.Stream, layers: []const u32, start: u64, count: u32) anyerror!be.Features {
            const self = of(ptr);
            if (layers.len != taps.plan.n) return error.TapsMismatch;
            const l = try self.lane(s);
            if (start + count > l.seq.fed) return error.RowsNotHeld;
            return rows(self, l, start, count);
        }

        /// The prompt pass, each chunk's rows handed to the drafter while the ring still holds them.
        pub fn prefill(ptr: *anyopaque, s: *lanes.Stream, layers: []const u32, sink: be.FeatureSink) anyerror!void {
            const self = of(ptr);
            if (layers.len != taps.plan.n) return error.TapsMismatch;
            const l = try self.open(s);
            while (!s.yields()) {
                const at = l.filled orelse return;
                const done = try self.step(s, l, 0);
                const to: usize = l.filled orelse s.prompt().len;
                if (to > at) try sink.take(sink.ptr, s, try rows(self, l, at, @intCast(to - at)), at);
                if (done) return;
            }
            s.keepInterruptedPrefill(@intCast(l.filled.?));
            return error.Yielded;
        }
    };
}

/// `--drafter DIR` over the loaded engine `p` (cuda_dflash.zig), as native/cuda_drafted.zig calls it.
pub fn openDrafter(comptime Cuda: type) fn (std.mem.Allocator, std.Io, *anyopaque, []const u8, u8) anyerror!@import("cuda_dflash.zig").Opened {
    return struct {
        fn open(gpa: std.mem.Allocator, io: std.Io, p: *anyopaque, dir: []const u8, bits: u8) anyerror!@import("cuda_dflash.zig").Opened {
            const own: *Cuda = @ptrCast(@alignCast(p));
            if (own.ranks != null or own.head == null) return error.FlashNextDrafterNeedsOneRankAndHead;
            const opened = try @import("cuda_dflash.zig").open(gpa, io, own.engine, own.stream, &own.glue, ringRows(own.engine.chunk), dir, bits);
            errdefer opened.close(opened.ctx);
            // the depth rule prices a window by its rows: one row and eight timed here, the rest on their line
            const one = try windowMs(own, io, 1);
            const eight = try windowMs(own, io, 8);
            @import("cuda_dflash.zig").setCosts(opened.ctx, one, @max(0, eight - one) / 7.0);
            if (taps.w2G1On()) {
                probeSharedCosts(own, io, opened.ctx, one, eight);
            }
            return opened;
        }
    }.open;
}

/// Multi-lane boot probes on scratch seqs with NO tap rings bound; clears window graph caches afterwards.
/// Probe widths straddle kernel-switch boundaries 33, 64, and 128; unreachable/OOM widths fall back to affine continuation.
fn probeSharedCosts(own: anytype, io: std.Io, ctx: *anyopaque, one: f64, eight: f64) void {
    const mtp = @import("cuda_mtp.zig");
    const prompt = @import("cuda_prompt.zig");
    const env_rows = @import("sys").environment.read(usize, "TF_FLASHNEXT_WINDOW_ROWS", mtp.round_rows) catch mtp.round_rows;
    const logits_rows = own.logits.len / (wt.vocab * 2);
    const eff_cap = @min(@min(@min(env_rows, mtp.round_rows), own.engine.chunk), @min(logits_rows, 128));
    const max_rpl = @min(mtp.window(), 8);

    const saved_plan = taps.plan;
    taps.plan = .{};
    defer taps.plan = saved_plan;

    var points: [16]lanes.config.Cost = undefined;
    var n_pts: usize = 0;
    points[n_pts] = .{ .width = 1, .ms = one };
    n_pts += 1;
    if (eff_cap >= 8) {
        points[n_pts] = .{ .width = 8, .ms = eight };
        n_pts += 1;
    }

    const Spec = struct { lanes: usize, rpl: usize };
    const specs = [_]Spec{
        .{ .lanes = 2, .rpl = 1 }, // 2
        .{ .lanes = 2, .rpl = 4 }, // 8 (overrides lone 8 with actual shared pass)
        .{ .lanes = 4, .rpl = 4 }, // 16
        .{ .lanes = 8, .rpl = 3 }, // 24
        .{ .lanes = 8, .rpl = 4 }, // 32 (< 33)
        .{ .lanes = 12, .rpl = 3 }, // 36 (> 33)
        .{ .lanes = 12, .rpl = 4 }, // 48
        .{ .lanes = 16, .rpl = 4 }, // 64
        .{ .lanes = 16, .rpl = 6 }, // 96
        .{ .lanes = 16, .rpl = 8 }, // 128
    };

    var max_lanes: usize = 0;
    for (specs) |sp| {
        if (sp.lanes * sp.rpl <= eff_cap and sp.rpl <= max_rpl) max_lanes = @max(max_lanes, sp.lanes);
    }

    var seqs: [16]prompt.Seq = undefined;
    var made: usize = 0;
    defer {
        own.stream.synchronize() catch {};
        own.engine.graphs.clear(own.gpa);
        for (seqs[0..made]) |*sq| sq.deinit(own.gpa);
    }
    while (made < max_lanes) {
        seqs[made] = own.engine.newSeq(64) catch |err| {
            std.log.warn("flashnext: shared cost probe stopped at {d}/{d} scratch seqs ({s}); using affine tail", .{ made, max_lanes, @errorName(err) });
            break;
        };
        made += 1;
    }

    var ids: [8]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(1000 + i);
    var wins: [16]prompt.Engine.Window = undefined;
    for (specs) |sp| {
        const total = sp.lanes * sp.rpl;
        if (total > eff_cap or sp.rpl > max_rpl or sp.lanes > made or n_pts >= points.len) continue;
        var best: f64 = std.math.inf(f64);
        var ok = true;
        for (0..3) |_| {
            for (0..sp.lanes) |i| {
                seqs[i].fed = 0;
                seqs[i].history = .{ 0, 0 };
                wins[i] = .{ .seq = &seqs[i], .ids = ids[0..sp.rpl] };
            }
            own.stream.synchronize() catch {
                ok = false;
                break;
            };
            const t0 = std.Io.Clock.awake.now(io);
            own.engine.windows(@TypeOf(own.tri()), own.tri(), wins[0..sp.lanes], own.logits.ptr) catch |err| {
                std.log.warn("flashnext: shared cost probe {d}x{d}={d} failed ({s}); skipping", .{ sp.lanes, sp.rpl, total, @errorName(err) });
                ok = false;
                break;
            };
            own.stream.synchronize() catch {
                ok = false;
                break;
            };
            const elapsed = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
            if (std.math.isFinite(elapsed) and elapsed > 0) best = @min(best, elapsed);
        }
        if (ok and std.math.isFinite(best) and best > 0) {
            points[n_pts] = .{ .width = @intCast(total), .ms = best };
            n_pts += 1;
        }
    }
    @import("cuda_dflash.zig").setSharedCosts(ctx, points[0..n_pts], @min(mtp.round_rows, 128), true);
}

/// The quickest of three passes of `rows` rows on a scratch sequence, in ms.
fn windowMs(own: anytype, io: std.Io, rows: usize) !f64 {
    if (rows == 0 or rows > 16) return error.UnexpectedTensor;
    const cap = @max(@as(usize, 64), 3 * rows + 16);
    var seq = try own.engine.newSeq(cap);
    defer {
        own.stream.synchronize() catch {};
        own.engine.graphs.clear(own.gpa);
        seq.deinit(own.gpa);
    }
    var ids: [16]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(1000 + i);
    var best: f64 = std.math.inf(f64);
    for (0..3) |_| {
        try own.stream.synchronize();
        const t0 = std.Io.Clock.awake.now(io);
        try own.engine.forward(@TypeOf(own.tri()), own.tri(), &seq, ids[0..rows], .{});
        try own.stream.synchronize();
        best = @min(best, @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6);
    }
    return best;
}

test "a ring holds a whole prompt pass or the drafter's window, and the slack" {
    try std.testing.expectEqual(@as(usize, 2176), ringRows(64));
    try std.testing.expectEqual(@as(usize, 8320), ringRows(8192));
}
