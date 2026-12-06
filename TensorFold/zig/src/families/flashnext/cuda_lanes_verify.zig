//! A round's drafted windows grouped into shared verify passes (cuda_lanes.zig's verifyFn).
const std = @import("std");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const be = lanes.backend;

/// Windows a shared pass takes at most (a round's streams).
const round_streams = 32;

/// The drafted windows verified in shared passes of up to `cap` rows (both ranks' at TP=2), then drawn.
pub fn windows(self: anytype, wins: []const be.Window, out: []be.Verified, drafted: []const usize, row_ids: []const [mtp.max_rows]u32, cap: usize) !void {
    var seqs: [round_streams]*prompt.Seq = undefined;
    var ds: [round_streams]*mtp.Draft = undefined;
    var idss: [round_streams][]const u32 = undefined;
    var at: usize = 0;
    while (at < drafted.len) {
        var n: usize = 0;
        var rows: usize = 0;
        while (at + n < drafted.len and n < round_streams) : (n += 1) {
            const w = wins[drafted[at + n]];
            if (n > 0 and rows + w.rows() > cap) break;
            const l = try self.lane(w.stream);
            seqs[n] = &l.seq;
            ds[n] = &l.draft.?;
            idss[n] = row_ids[drafted[at + n]][0..w.rows()];
            rows += w.rows();
        }
        const draw_batch = @import("cuda_draw_batch.zig");
        const draw = @import("cuda_mtp_draw.zig");
        const sharded_head = @hasField(@TypeOf(self.*), "engine") and self.engine.head_q.n < @import("cuda_prompt_wt.zig").vocab;
        var k: usize = 0;
        var any_greedy = false;
        var any_sampled = false;
        var all_batched = (n > 1 or (self.ranks != null and sharded_head)) and cap > 1 and @hasDecl(@TypeOf(self.ops()), "verifyManyMode") and self.ops().h.draw_batch.on and !@import("cuda_batch_state.zig").verifyHostLogits();
        if (all_batched) {
            for (drafted[at..][0..n]) |wi| {
                const sm = wins[wi].stream.sampling;
                if (wins[wi].masks.len == 0 and mtp.isSampled(sm)) {
                    any_sampled = true;
                    if (k == 0 and draw.usable(sm.?)) k = sm.?.top_k;
                } else if (wins[wi].masks.len == 0) {
                    any_greedy = true;
                }
            }
            for (drafted[at..][0..n]) |wi| {
                if (!draw_batch.matching(wins[wi].stream.sampling, wins[wi].masks, k)) {
                    all_batched = false;
                    break;
                }
            }
        }
        var any_logprobs = false;
        for (drafted[at..][0..n]) |wi| {
            if (out[wi].rows.len > 0) {
                any_logprobs = true;
                break;
            }
        }
        // Distributed sharded lm_head local argmax / top-K on TP2/TP4 when SHARD_HEAD=1 (CONC_1, CONC_N, and mixed greedy+sampled!).
        // Disabled strictly when a window requests logprobs so full unmasked BF16 logits stay available (0% overhead when false).
        const head_reduce: u8 = if (self.ranks != null and sharded_head and all_batched and !any_logprobs)
            (if (any_sampled and k >= 1 and k <= 64) @as(u8, @intCast(k + 1)) else if (any_greedy) 1 else 0)
        else
            0;
        const single_reduced = n == 1 and cap > 1 and head_reduce != 0 and self.ranks != null and @hasDecl(@TypeOf(self.ranks.?.*), "verifyManyReduce");
        const rank_wire = @import("cuda_rank_wire.zig");
        var pending_ack: ?rank_wire.Header = null;
        errdefer if (pending_ack != null) {
            if (@hasDecl(@TypeOf(self.ranks.?.*), "poison")) self.ranks.?.poison();
        };
        if (single_reduced) {
            if (@hasDecl(@TypeOf(self.ranks.?.*), "verifyManyReduceBegin")) {
                pending_ack = try self.ranks.?.verifyManyReduceBegin(@TypeOf(self.tri()), self.tri(), seqs[0..1], ds[0..1], idss[0..1], self.logits.ptr, false, head_reduce);
            } else {
                try self.ranks.?.verifyManyReduce(@TypeOf(self.tri()), self.tri(), seqs[0..1], ds[0..1], idss[0..1], self.logits.ptr, false, head_reduce);
            }
        } else if (n == 1 or cap <= 1) {
            // TF_FLASHNEXT_GRAPH_TAIL: draws' own condition for its row best, known before the pass
            for (drafted[at..][0..n], ds[0..n]) |wi, d| d.best_ahead = draw.bestFirst(wins[wi].stream.sampling, wins[wi].masks);
            for (seqs[0..n], ds[0..n], idss[0..n]) |q, d, ids| try self.ops().verify(q, d, ids);
        } else if (self.ranks) |r| {
            if (@hasDecl(@TypeOf(r.*), "verifyManyReduceBegin")) {
                pending_ack = try r.verifyManyReduceBegin(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr, !all_batched, head_reduce);
            } else if (@hasDecl(@TypeOf(r.*), "verifyManyReduce")) {
                try r.verifyManyReduce(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr, !all_batched, head_reduce);
            } else if (@hasDecl(@TypeOf(r.*), "verifyManyMode")) {
                try r.verifyManyMode(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr, !all_batched);
            } else {
                try r.verifyMany(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
            }
        } else {
            if (@hasDecl(@TypeOf(self.ops()), "verifyManyMode")) {
                try self.ops().verifyManyMode(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr, !all_batched);
            } else {
                try self.ops().verifyMany(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
            }
        }
        if ((n > 1 and cap > 1) or single_reduced) {
            var sms: [round_streams]?mtp.Sampling = undefined;
            var masks: [round_streams][]const u32 = undefined;
            var outputs: [round_streams][]u32 = undefined;
            for (drafted[at..][0..n], 0..) |wi, i| {
                sms[i] = wins[wi].stream.sampling;
                masks[i] = wins[wi].masks;
                outputs[i] = out[wi].sampled[0..wins[wi].rows()];
            }
            if (head_reduce != 0 and @hasDecl(@TypeOf(self.ops()), "drawsManyReduced")) {
                try self.ops().drawsManyReduced(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
            } else {
                try self.ops().drawsMany(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
            }
        } else for (drafted[at..][0..n], ds[0..n]) |wi, d| try self.ops().draws(d, wins[wi].stream.sampling, wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
        if (pending_ack) |h| {
            if (@hasDecl(@TypeOf(self.ranks.?.*), "verifyManyReduceFinish")) {
                try self.ranks.?.verifyManyReduceFinish(h);
            }
        }
        // Populate raw unmasked OpenAI logprobs strictly for windows that asked (`out[wi].rows.len > 0`).
        // Fast path (`!any_logprobs`) executes zero synchronization and zero DtoH copies, leaving `device_lanes` intact.
        if (any_logprobs) {
            if (comptime @hasField(@TypeOf(self.*), "stream") and @hasField(@TypeOf(self.*), "gpa")) {
                const vocab = prompt.vocabulary;
                const shared_pass = n > 1 and cap > 1;
                try self.stream.synchronize();
                var row0: usize = 0;
                for (drafted[at..][0..n], ds[0..n]) |wi, d| {
                    const wr = wins[wi].rows();
                    defer row0 += wr;
                    if (out[wi].rows.len == 0) continue;
                    const take_rows = @min(out[wi].rows.len, wr);
                    const need_u16 = take_rows * vocab;
                    const temp = d.host.len < need_u16;
                    const host_u16 = if (temp) try self.gpa.alloc(u16, need_u16) else d.host[0..need_u16];
                    defer if (temp) self.gpa.free(host_u16);
                    const src_ptr: u64 = if (shared_pass) self.logits.ptr + row0 * vocab * 2 else d.logits.ptr;
                    const dst_bytes = std.mem.sliceAsBytes(host_u16);
                    try self.stream.d.check(self.stream.d.api.cuMemcpyDtoH_v2(dst_bytes.ptr, src_ptr, dst_bytes.len), "cuMemcpyDtoH");
                    if (comptime @import("builtin").cpu.arch.endian() != .little) {
                        for (host_u16) |*w| w.* = std.mem.littleToNative(u16, w.*);
                    }
                    const top_n = wins[wi].stream.logprobs orelse 0;
                    for (0..take_rows) |r| {
                        const pick = out[wi].sampled[r];
                        if (pick >= vocab) return error.UnexpectedTensor;
                        out[wi].rows[r] = lanes.logprob.bf16Row(host_u16[r * vocab ..][0..vocab], pick, top_n);
                    }
                }
            }
        }
        at += n;
    }
}

test {
    _ = @import("cuda_lanes_verify_test.zig");
}
