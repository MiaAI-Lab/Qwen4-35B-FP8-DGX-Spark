//! Owned affine or native lane projections; packed device views borrow these exact buffers.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

pub const Projection = struct {
    w: cuda.DeviceBuffer,
    s: cuda.DeviceBuffer,
    b: cuda.DeviceBuffer,
    n: usize,
    k: usize,
    native: ?cuda.qmmf.Weight = null,
    /// Optional dual prefill copy (e.g. .fp8g while `native` is .fp4 under Wave 3 G5), owned here.
    prompt_w: ?cuda.DeviceBuffer = null,
    prompt_s: ?cuda.DeviceBuffer = null,
    prompt_native: ?cuda.qmmf.Weight = null,

    pub fn free(self: *Projection) void {
        self.w.free();
        self.s.free();
        self.b.free();
        if (self.prompt_w) |*pw| pw.free();
        if (self.prompt_s) |*ps| ps.free();
        self.prompt_w = null;
        self.prompt_s = null;
        self.prompt_native = null;
    }

    pub fn empty(d: *const cuda.Driver) Projection {
        const z: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        return .{ .w = z, .s = z, .b = z, .n = 0, .k = 0 };
    }

    /// Single source of truth selecting decode vs prefill native weight views (Red1 X1 + G5 guardrail).
    /// Keyed strictly by `is_prompt` (never row count `m` alone) so wide verify windows (e.g. n=128) stay
    /// on the decode weight and producer/consumer pre-quantization checks always agree.
    pub fn activeWeight(self: Projection, m: usize, is_prompt: bool) ?cuda.qmmf.Weight {
        _ = m;
        if (is_prompt) {
            if (self.prompt_native) |pw| return pw;
        }
        return self.native;
    }

    /// Resident dual prefill copy bytes owned by this projection (0 when single-copy).
    pub fn dualBytes(self: Projection) u64 {
        const pw: u64 = if (self.prompt_w) |buf| buf.len else 0;
        const ps: u64 = if (self.prompt_s) |buf| buf.len else 0;
        return pw + ps;
    }
};

/// Repack the checkpoint's BF16 bits without rounding or widening the resident weight.
pub fn dense(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    const input = try gpa.alloc(u16, count);
    defer gpa.free(input);
    for (input, 0..) |*v, i| v.* = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
    const tiled = try gpa.alloc(u16, cuda.nvfp4.padded(n) * k);
    defer gpa.free(tiled);
    cuda.qmmf.packBf16(tiled, input, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(tiled));
    p.n = n;
    p.k = k;
    p.native = cuda.modelopt.bf16Weight(p.w.ptr, n, k);
    return p;
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToE4M3(val: f32) u8 {
    const bits: u32 = @bitCast(val);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const abs_val = @abs(val);
    if (abs_val >= 448.0) return sign | 0x7E;
    if (abs_val < 0.0009765625) return sign;
    if (abs_val < 0.015625) {
        const m: u32 = @intFromFloat(@round(abs_val * 512.0));
        return sign | @as(u8, @intCast(@min(m, 8)));
    }
    const abits = bits & 0x7FFFFFFF;
    const exp_f32: i32 = @as(i32, @intCast(abits >> 23)) - 127;
    const mant = abits & 0x7FFFFF;
    const lsb = (mant >> 20) & 1;
    const round_inc: u32 = if ((mant & 0xFFFFF) > 0x80000 or ((mant & 0xFFFFF) == 0x80000 and lsb == 1)) 1 else 0;
    const rounded = ((@as(u32, @intCast(exp_f32 + 7)) << 3) | (mant >> 20)) + round_inc;
    return sign | @as(u8, @intCast(@min(rounded, 0x7E)));
}

/// Quantize a BF16 [n, k] projection at load time to per-64-element E4M3 (FP8G) with FP32 scales.
pub fn denseFp8g(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    const npad = cuda.fp8.padded(n);
    const kg = k / 64;
    const raw_codes = try gpa.alloc(u8, count);
    defer gpa.free(raw_codes);
    const scales = try gpa.alloc(f32, npad * kg);
    defer gpa.free(scales);
    @memset(scales, 1.0);
    for (0..n) |r| {
        const tile = r / 64;
        const c = r % 64;
        for (0..kg) |g| {
            const base = r * k + g * 64;
            var amax: f32 = 0.0;
            var vals: [64]f32 = undefined;
            for (0..64) |i| {
                const v = bf16ToF32(std.mem.readInt(u16, t.bytes[(base + i) * 2 ..][0..2], .little));
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const sc: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
            scales[(tile * kg + g) * 64 + c] = sc;
            for (0..64) |i| raw_codes[base + i] = f32ToE4M3(vals[i] * inv);
        }
    }
    const codes = try gpa.alloc(u8, npad * k);
    defer gpa.free(codes);
    cuda.fp8.packCodes(codes, raw_codes, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, codes);
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(scales));
    p.n = n;
    p.k = k;
    p.native = cuda.fp8.weight(p.w.ptr, p.s.ptr, n, k);
    return p;
}

/// E4M3 codes and UE8M0 group-32 scales are permuted only; calibration metadata is not applied as another scale.
pub fn mxfp8(gpa: std.mem.Allocator, driver: *const cuda.Driver, w: core.safetensors.Tensor, s: core.safetensors.Tensor) !Projection {
    if (w.rank != 2 or w.dtype != .f8_e4m3 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = w.dim(0);
    const k = w.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (w.bytes.len != count or !s.is(.u8, &.{ n, k / 32 }) or s.bytes.len != count / 32)
        return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, cuda.mxfp8.padded(n) * k);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, codes.len / 32);
    defer gpa.free(scales);
    cuda.mxfp8.packCodes(codes, w.bytes, n, k);
    cuda.mxfp8.packScales(scales, s.bytes, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, codes);
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(driver, scales);
    p.n = n;
    p.k = k;
    p.native = cuda.mxfp8.weight(p.w.ptr, p.s.ptr, n, k);
    return p;
}

/// Non-negative finite f32 to E4M3fn byte with round-to-nearest-even (saturates at 0x7E = 448.0, never emits NaN).
pub fn f32ToE4M3RnePos(val: f32) u8 {
    if (!(val > 0.0)) return 0;
    if (val >= 448.0) return 0x7E;
    if (val < 0.015625) {
        const scaled = @as(f64, val) * 512.0;
        const fl = @floor(scaled);
        const frac = scaled - fl;
        const m0: u32 = @intFromFloat(fl);
        const inc: u32 = if (frac > 0.5 or (frac == 0.5 and (m0 & 1) == 1)) 1 else 0;
        return @intCast(@min(m0 + inc, 8));
    }
    const abits: u32 = @as(u32, @bitCast(val)) & 0x7FFFFFFF;
    const exp_f32: i32 = @as(i32, @intCast(abits >> 23)) - 127;
    const mant = abits & 0x7FFFFF;
    const rem = mant & 0xFFFFF;
    const lsb = (mant >> 20) & 1;
    const round_inc: u32 = if (rem > 0x80000 or (rem == 0x80000 and lsb == 1)) 1 else 0;
    const rounded = ((@as(u32, @intCast(exp_f32 + 7)) << 3) | (mant >> 20)) + round_inc;
    return @intCast(@min(rounded, 0x7E));
}

/// Exact IEEE decode of an FP8 E4M3fn byte to f32 (0x7F/0xFF -> NaN).
pub fn e4m3ToF32(b: u8) f32 {
    const neg = (b & 0x80) != 0;
    const exp: u32 = (b >> 3) & 0xF;
    const mant: u32 = b & 0x7;
    if (exp == 15 and mant == 7) return std.math.nan(f32);
    const mag: f32 = if (exp == 0)
        @as(f32, @floatFromInt(mant)) * (1.0 / 512.0)
    else
        std.math.ldexp(@as(f32, @floatFromInt(8 + mant)), @as(i32, @intCast(exp)) - 10);
    return if (neg) -mag else mag;
}

/// Nearest E2M1 nibble (ties to even code, saturating at 6, canonicalizing -0 to +0), matching nvfp4q.cuh.
pub fn f32ToE2M1(val: f32) u4 {
    const a = @abs(val);
    const c: u4 = if (a <= 0.25)
        0
    else if (a < 0.75)
        1
    else if (a <= 1.25)
        2
    else if (a < 1.75)
        3
    else if (a <= 2.5)
        4
    else if (a < 3.5)
        5
    else if (a <= 5.0)
        6
    else
        7;
    return if (val < 0.0 and c != 0) (c | 8) else c;
}

/// Exact decode of an E2M1 nibble to f32.
pub fn e2m1ToF32(nib: u4) f32 {
    const mags = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const mag = mags[nib & 7];
    return if ((nib & 8) != 0 and mag != 0.0) -mag else mag;
}

pub const Nvfp4Quant = struct {
    words: []u32,
    scales: []u8,
    global_scale: f32,
    underflow_blocks: usize,

    pub fn deinit(self: *Nvfp4Quant, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
        gpa.free(self.scales);
        self.* = undefined;
    }
};

/// Quantize finite BF16 [n, k] weights directly into dense QMMF NVFP4 packed words and group-16 E4M3 scales.
/// Never double-quantizes from FP8; rejects non-finite inputs or scale products and emits zero codes for zero scales.
pub fn quantizeBf16ToNvfp4(gpa: std.mem.Allocator, bf16_bytes: []const u8, n: usize, k: usize) !Nvfp4Quant {
    if (n == 0 or k == 0 or k % 64 != 0) return error.UnexpectedTensor;
    const count = try std.math.mul(usize, n, k);
    if (bf16_bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    const npad = cuda.nvfp4.padded(n);
    const word_count = try std.math.mul(usize, try std.math.mul(usize, npad / 64, k / 64), 512);
    const scale_count = try std.math.mul(usize, npad, k / 16);
    const words = try gpa.alloc(u32, word_count);
    errdefer gpa.free(words);
    const scales = try gpa.alloc(u8, scale_count);
    errdefer gpa.free(scales);

    var amax_tensor: f32 = 0.0;
    for (0..count) |i| {
        const v = bf16ToF32(std.mem.readInt(u16, bf16_bytes[i * 2 ..][0..2], .little));
        if (!std.math.isFinite(v)) return error.NonFiniteWeight;
        const av = @abs(v);
        if (av > amax_tensor) amax_tensor = av;
    }
    if (amax_tensor == 0.0) {
        @memset(words, 0);
        @memset(scales, 0);
        return .{ .words = words, .scales = scales, .global_scale = 1.0, .underflow_blocks = 0 };
    }
    const global_scale: f32 = @floatCast(@as(f64, amax_tensor) / (6.0 * 448.0));
    if (!std.math.isFinite(global_scale) or !(global_scale > 0.0) or !std.math.isFinite(1.0 / global_scale))
        return error.NonFiniteWeight;

    const raw_codes = try gpa.alloc(u8, count / 2);
    defer gpa.free(raw_codes);
    const raw_scales = try gpa.alloc(u8, count / 16);
    defer gpa.free(raw_scales);
    const groups = k / 16;
    const g_f64: f64 = global_scale;
    var underflow_blocks: usize = 0;

    for (0..n) |r| {
        const row_in = r * k;
        const row_codes = r * (k / 2);
        const row_scales = r * groups;
        for (0..groups) |g| {
            const base = row_in + g * 16;
            var vals: [16]f32 = undefined;
            var amax: f32 = 0.0;
            for (0..16) |i| {
                const v = bf16ToF32(std.mem.readInt(u16, bf16_bytes[(base + i) * 2 ..][0..2], .little));
                vals[i] = v;
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const dst_codes = raw_codes[row_codes + g * 8 ..][0..8];
            if (amax == 0.0) {
                raw_scales[row_scales + g] = 0;
                @memset(dst_codes, 0);
                continue;
            }
            const target_sf: f64 = (@as(f64, amax) / 6.0) / g_f64;
            if (!std.math.isFinite(target_sf)) return error.NonFiniteWeight;
            const sf8 = f32ToE4M3RnePos(@floatCast(target_sf));
            const sf = e4m3ToF32(sf8);
            if (!std.math.isFinite(sf)) return error.NonFiniteWeight;
            if (sf == 0.0) {
                underflow_blocks += 1;
                raw_scales[row_scales + g] = 0;
                @memset(dst_codes, 0);
                continue;
            }
            const denom: f64 = g_f64 * @as(f64, sf);
            if (!std.math.isFinite(denom) or !(denom > 0.0)) return error.NonFiniteWeight;
            raw_scales[row_scales + g] = sf8;
            for (0..8) |pair| {
                const lo: u8 = f32ToE2M1(@floatCast(@as(f64, vals[2 * pair]) / denom));
                const hi: u8 = f32ToE2M1(@floatCast(@as(f64, vals[2 * pair + 1]) / denom));
                dst_codes[pair] = lo | (hi << 4);
            }
        }
    }

    cuda.nvfp4.packWords(words, raw_codes, n, k);
    cuda.nvfp4.packScales(scales, raw_scales, n, k);
    return .{ .words = words, .scales = scales, .global_scale = global_scale, .underflow_blocks = underflow_blocks };
}

/// Quantize a BF16 [n, k] checkpoint tensor at load time to dense QMMF NVFP4 (group-16 E4M3 + FP32 global scale).
pub fn denseNvfp4(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    var q = try quantizeBf16ToNvfp4(gpa, t.bytes, n, k);
    defer q.deinit(gpa);
    if (q.underflow_blocks > 0) {
        std.log.warn("flashnext: G5 NVFP4 [{d}, {d}] flushed {d} nonzero 16-elem blocks to zero scale", .{ n, k, q.underflow_blocks });
    }
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(q.words));
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(driver, q.scales);
    p.n = n;
    p.k = k;
    p.native = cuda.nvfp4.weight(p.w.ptr, p.s.ptr, q.global_scale, n, k);
    return p;
}

/// Build a dual-view projection strictly from original BF16 checkpoint tensors: NVFP4 for decode, .fp8g for prefill.
pub fn denseNvfp4Dual(gpa: std.mem.Allocator, driver: *const cuda.Driver, decode_t: core.safetensors.Tensor, prompt_t: core.safetensors.Tensor) !Projection {
    var p = try denseNvfp4(gpa, driver, decode_t);
    errdefer p.free();
    const fp8 = try denseFp8g(gpa, driver, prompt_t);
    p.prompt_w = fp8.w;
    p.prompt_s = fp8.s;
    p.prompt_native = fp8.native;
    return p;
}

/// Build a prefill-only .fp8g projection (`native = null`, `prompt_native = .fp8g`) for interleaved shared_gu under G5.
pub fn promptOnlyFp8g(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    const fp8 = try denseFp8g(gpa, driver, t);
    var p = Projection.empty(driver);
    p.n = fp8.n;
    p.k = fp8.k;
    p.prompt_w = fp8.w;
    p.prompt_s = fp8.s;
    p.prompt_native = fp8.native;
    return p;
}

fn f32ToBf16Bytes(v: f32) [2]u8 {
    const bits: u32 = @bitCast(v);
    const hi: u16 = @intCast(bits >> 16);
    var out: [2]u8 = undefined;
    std.mem.writeInt(u16, &out, hi, .little);
    return out;
}

fn unpackNvfp4Elem(q: Nvfp4Quant, n: usize, k: usize, row: usize, col: usize) f32 {
    const npad = cuda.nvfp4.padded(n);
    _ = npad;
    const kg = k / 64;
    const t = row / 64;
    const c = row % 64;
    const g = col / 64;
    const in64 = col % 64;
    const sf8 = q.scales[((t * kg + g) * 64 + c) * 4 + (in64 / 16)];
    const sf = e4m3ToF32(sf8);
    const v = in64 / 32;
    const rem32 = in64 % 32;
    const lane = (c % 8) * 4 + ((rem32 % 8) / 2);
    const j = c / 8;
    const offs = [8]usize{ 0, 8, 16, 24, 1, 9, 17, 25 };
    const want_off = (rem32 / 8) * 8 + (rem32 & 1);
    const p_idx = std.mem.indexOfScalar(usize, &offs, want_off).?;
    const idx = (((t * kg + g) * 8 + j) * 32 + lane) * 2 + v;
    const nib: u4 = @intCast((q.words[idx] >> @intCast(4 * p_idx)) & 0xF);
    return q.global_scale * sf * e2m1ToF32(nib);
}

test "G5 NVFP4 quantization: E2M1 ties-to-even, E4M3 subnormals, shapes 63..129, padding, zero, underflow, nonfinite" {
    const gpa = std.testing.allocator;
    // E2M1 ties-to-even and -0.0 canonicalization
    try std.testing.expectEqual(@as(u4, 0), f32ToE2M1(0.0));
    try std.testing.expectEqual(@as(u4, 0), f32ToE2M1(-0.0));
    try std.testing.expectEqual(@as(u4, 0), f32ToE2M1(-0.25));
    try std.testing.expectEqual(@as(u4, 1), f32ToE2M1(0.5));
    try std.testing.expectEqual(@as(u4, 2), f32ToE2M1(0.75)); // tie -> even 1.0
    try std.testing.expectEqual(@as(u4, 2), f32ToE2M1(1.25)); // tie -> even 1.0
    try std.testing.expectEqual(@as(u4, 4), f32ToE2M1(1.75)); // tie -> even 2.0
    try std.testing.expectEqual(@as(u4, 4), f32ToE2M1(2.5)); // tie -> even 2.0
    try std.testing.expectEqual(@as(u4, 6), f32ToE2M1(3.5)); // tie -> even 4.0
    try std.testing.expectEqual(@as(u4, 6), f32ToE2M1(5.0)); // tie -> even 4.0
    try std.testing.expectEqual(@as(u4, 7), f32ToE2M1(5.01));
    try std.testing.expectEqual(@as(u4, 7 | 8), f32ToE2M1(-100.0));

    // E4M3 round-to-nearest-even subnormals & saturation (never 0x7F/0xFF)
    try std.testing.expectEqual(@as(u8, 0x00), f32ToE4M3RnePos(0.0009765625)); // 0.5/512 -> even 0
    try std.testing.expectEqual(@as(u8, 0x02), f32ToE4M3RnePos(0.0029296875)); // 1.5/512 -> even 2
    try std.testing.expectEqual(@as(u8, 0x08), f32ToE4M3RnePos(0.015625));
    try std.testing.expectEqual(@as(u8, 0x7E), f32ToE4M3RnePos(448.0));
    try std.testing.expectEqual(@as(u8, 0x7E), f32ToE4M3RnePos(9999.0));
    try std.testing.expectEqual(@as(f32, 448.0), e4m3ToF32(0x7E));
    try std.testing.expect(std.math.isNan(e4m3ToF32(0x7F)));

    // Rejected K=48
    var bad_k: [64 * 48 * 2]u8 = @splat(0);
    try std.testing.expectError(error.UnexpectedTensor, quantizeBf16ToNvfp4(gpa, &bad_k, 64, 48));

    // Exact dequant round-trip & zero padding for N = 63, 64, 65, 127, 128, 129 and K = 64, 128
    for ([_]usize{ 63, 64, 65, 127, 128, 129 }) |n| {
        for ([_]usize{ 64, 128 }) |k| {
            const raw = try gpa.alloc(u8, n * k * 2);
            defer gpa.free(raw);
            for (0..n) |r| {
                for (0..k) |c| {
                    const sign: f32 = if (((r + c) & 1) == 0) 1.0 else -1.0;
                    const mag: f32 = @as(f32, @floatFromInt(((r * 7 + c * 3) % 6) + 1)) * 0.25;
                    const b = f32ToBf16Bytes(sign * mag);
                    @memcpy(raw[(r * k + c) * 2 ..][0..2], &b);
                }
            }
            var q = try quantizeBf16ToNvfp4(gpa, raw, n, k);
            defer q.deinit(gpa);
            try std.testing.expectEqual(@as(usize, 0), q.underflow_blocks);
            const npad = cuda.nvfp4.padded(n);
            try std.testing.expectEqual(npad * k / 8, q.words.len);
            try std.testing.expectEqual(npad * (k / 16), q.scales.len);
            // Sample exact interior values match tightly
            var max_err: f32 = 0.0;
            for ([_]usize{ 0, n / 2, n - 1 }) |r| {
                for (0..k) |c| {
                    const orig = bf16ToF32(std.mem.readInt(u16, raw[(r * k + c) * 2 ..][0..2], .little));
                    const deq = unpackNvfp4Elem(q, n, k, r, c);
                    max_err = @max(max_err, @abs(orig - deq));
                }
            }
            try std.testing.expect(max_err < 0.25);
            // Padded rows past n are strictly zero
            if (n < npad) {
                for (0..k) |c| {
                    try std.testing.expectEqual(@as(f32, 0.0), unpackNvfp4Elem(q, n, k, n, c));
                    try std.testing.expectEqual(@as(f32, 0.0), unpackNvfp4Elem(q, n, k, npad - 1, c));
                }
            }
        }
    }

    // All-zero tensor
    var zeros: [64 * 64 * 2]u8 = @splat(0);
    var qz = try quantizeBf16ToNvfp4(gpa, &zeros, 64, 64);
    defer qz.deinit(gpa);
    try std.testing.expectEqual(@as(f32, 1.0), qz.global_scale);
    for (qz.words) |w| try std.testing.expectEqual(@as(u32, 0), w);
    for (qz.scales) |s| try std.testing.expectEqual(@as(u8, 0), s);

    // Nonzero block underflow -> scale 0, codes 0, counted
    var uf: [64 * 64 * 2]u8 = @splat(0);
    @memcpy(uf[0..2], &f32ToBf16Bytes(1000.0)); // block 0 sets global_scale ~ 0.372
    @memcpy(uf[16 * 2 ..][0..2], &f32ToBf16Bytes(1e-6)); // block 1 target_sf ~ 4.48e-7 << 0.000976 -> 0
    var qu = try quantizeBf16ToNvfp4(gpa, &uf, 64, 64);
    defer qu.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), qu.underflow_blocks);
    try std.testing.expectEqual(@as(f32, 0.0), unpackNvfp4Elem(qu, 64, 64, 0, 16));

    // Non-finite rejection
    var nf: [64 * 64 * 2]u8 = @splat(0);
    std.mem.writeInt(u16, nf[0..2], 0x7FC0, .little); // NaN
    try std.testing.expectError(error.NonFiniteWeight, quantizeBf16ToNvfp4(gpa, &nf, 64, 64));
    std.mem.writeInt(u16, nf[0..2], 0x7F80, .little); // +Inf
    try std.testing.expectError(error.NonFiniteWeight, quantizeBf16ToNvfp4(gpa, &nf, 64, 64));
    std.mem.writeInt(u16, nf[0..2], 0xFF80, .little); // -Inf
    try std.testing.expectError(error.NonFiniteWeight, quantizeBf16ToNvfp4(gpa, &nf, 64, 64));
}

test "G5 activeWeight selects strictly by pass kind is_prompt across M=1/127/128/129" {
    const z: cuda.DeviceBuffer = .{ .d = undefined, .ptr = 0, .len = 0 };
    const p: Projection = .{
        .w = z,
        .s = z,
        .b = z,
        .n = 12288,
        .k = 2048,
        .native = cuda.nvfp4.weight(0x1000, 0x2000, 0.01, 12288, 2048),
        .prompt_native = cuda.fp8.weight(0x3000, 0x4000, 12352, 2048),
    };
    for ([_]usize{ 1, 127, 128, 129 }) |m| {
        const dec = p.activeWeight(m, false).?;
        const prm = p.activeWeight(m, true).?;
        try std.testing.expectEqual(cuda.qmmf.Mode.fp4, dec.mode);
        try std.testing.expectEqual(@as(u32, 12288), dec.n);
        try std.testing.expectEqual(cuda.qmmf.Mode.fp8g, prm.mode);
        try std.testing.expectEqual(@as(u32, 12352), prm.n);
    }
    // Prompt-only shared_gu view returns null on decode, .fp8g on prompt.
    const gu: Projection = .{
        .w = z,
        .s = z,
        .b = z,
        .n = 1024,
        .k = 2048,
        .native = null,
        .prompt_native = cuda.fp8.weight(0x5000, 0x6000, 1024, 2048),
    };
    for ([_]usize{ 1, 127, 128, 129 }) |m| {
        try std.testing.expect(gu.activeWeight(m, false) == null);
        try std.testing.expectEqual(cuda.qmmf.Mode.fp8g, gu.activeWeight(m, true).?.mode);
    }
}
