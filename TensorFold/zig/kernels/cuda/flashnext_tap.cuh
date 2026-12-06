// Flash Next's taps for an external drafter (fn_tap_rows), included by flashnext_hc.cu.
#pragma once

// A drafter's tap of a layer's output: row r's S streams reduced to D columns (mode 0 their mean, 1 their sum, 2 + s
// stream s alone) into slot `at` of the ring row its position POS0[0] + r takes (R rows of `width`). Grid (rows).
extern "C" __global__ void fn_tap_rows(const __nv_bfloat16* __restrict__ H, const int* __restrict__ POS0,
                                       __nv_bfloat16* __restrict__ RING, int R, int width, int at, int D, int S, int mode) {
    const int r = blockIdx.x;
    const long long p = (long long)POS0[0] + r;
    const __nv_bfloat16* src = H + (size_t)r * S * D;
    __nv_bfloat16* dst = RING + (size_t)(p % R) * width + at;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = 0.0f;
        if (mode >= 2) {
            v = __bfloat162float(src[(size_t)(mode - 2) * D + c]);
        } else {
            for (int s = 0; s < S; ++s) v = __fadd_rn(v, __bfloat162float(src[(size_t)s * D + c]));
            if (mode == 0) v = __fmul_rn(v, 1.0f / (float)S);
        }
        dst[c] = __float2bfloat16_rn(v);
    }
}

// Multi-lane drafter tap reading per-lane ring pointers from EXTRA[2*32 + lane] (0 = unbound/skip)
// and row->lane / pos / rows / row0 from LI (matching cuda_batch_lanes.zig). Grid (total_rows).
// Calls grid_wait() before reading H so PDL launch behind upmix_norm_decode_body is race-free.
extern "C" __global__ void fn_tap_rows_lanes(const __nv_bfloat16* __restrict__ H,
                                             const unsigned long long* __restrict__ EXTRA,
                                             const int* __restrict__ LI,
                                             int R, int width, int at, int D, int S, int mode) {
    const int gr = blockIdx.x;
    if (gr < 0 || gr >= 256) return;
    const int lane = LI[4 * 32 + gr];
    if (lane < 0 || lane >= 32) return;
    const unsigned long long ring_u = EXTRA[2 * 32 + lane];
    if (ring_u == 0ull || R <= 0) return;
    const int lr = gr - LI[3 * 32 + lane];
    if (lr < 0 || lr >= LI[2 * 32 + lane]) return;
    const long long p = (long long)LI[32 + lane] + lr;
    if (p < 0) return;
    qmm_frag::grid_wait();
    const __nv_bfloat16* src = H + (size_t)gr * S * D;
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(ring_u) + (size_t)(p % R) * width + at;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = 0.0f;
        if (mode >= 2) {
            v = __bfloat162float(src[(size_t)(mode - 2) * D + c]);
        } else {
            for (int s = 0; s < S; ++s) v = __fadd_rn(v, __bfloat162float(src[(size_t)s * D + c]));
            if (mode == 0) v = __fmul_rn(v, 1.0f / (float)S);
        }
        dst[c] = __float2bfloat16_rn(v);
    }
    qmm_frag::grid_launch();
}
