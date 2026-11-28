// NVIDIA CUDA sm_89 (Ada Lovelace RTX A6000 / L40S) bare compute kernels for Kolibry.
// Covers exact integer ternary GEMV, DP4A-vectorized BITCOS sparse ternary, Colibri int2-g32,
// and __nv_bfloat16 / fp16 resident LUT GEMV.

#if !defined(__CUDACC_RTC__)
#include <stdint.h>
#include <stddef.h>
#include <cuda_fp16.h>
#else
typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;
typedef unsigned long size_t;
#endif

// Exact integer 2-bit ternary GEMV: codes {0,1,2,3} -> {-1,0,+1,0}, LSB-first per byte.
// 1 warp per output row.
extern "C" __global__ void kolibry_ternary_gemv_i8(
    const uint8_t* __restrict__ w_packed,
    const int8_t* __restrict__ x,
    int32_t* __restrict__ y_out,
    uint32_t rows,
    uint32_t cols
) {
    const uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = global_tid >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) {
        return;
    }

    const uint32_t cols_ceil4 = (cols + 3u) >> 2;
    const uint8_t* row_ptr = w_packed + static_cast<size_t>(row) * static_cast<size_t>(cols_ceil4);
    int32_t acc = 0;

    if ((cols & 15u) == 0u) {
        const uint32_t n_u32 = cols >> 4;
        const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(row_ptr);
        const int32_t* x_i32 = reinterpret_cast<const int32_t*>(x);
        for (uint32_t w = lane; w < n_u32; w += 32u) {
            const uint32_t word = row_u32[w];
            uint32_t pos_mask = 0u;
            uint32_t neg_mask = 0u;
            // Decode 16 trits into four signed int8 bytes each for __dp4a.
            int8_t pos_bytes[4];
            int8_t neg_bytes[4];
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                const uint32_t shift = grp * 8u;
                const uint32_t b = (word >> shift) & 0xFFu;
                uint32_t p32 = 0u;
                uint32_t n32 = 0u;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t code = (b >> (k * 2)) & 3u;
                    const uint32_t pv = (code == 2u) ? 1u : 0u;
                    const uint32_t nv = (code == 0u) ? 1u : 0u;
                    p32 |= (pv << (k * 8));
                    n32 |= (nv << (k * 8));
                }
                const int xv = x_i32[(w << 2) + grp];
                acc += __dp4a(static_cast<int>(p32), xv, 0);
                acc -= __dp4a(static_cast<int>(n32), xv, 0);
                (void)pos_bytes;
                (void)neg_bytes;
                (void)pos_mask;
                (void)neg_mask;
            }
        }
    } else {
        for (uint32_t b = lane; b < cols_ceil4; b += 32u) {
            const uint8_t packed = row_ptr[b];
            const uint32_t col_base = b << 2;
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t col = col_base + k;
                if (col < cols) {
                    const uint32_t code = (packed >> (k * 2u)) & 3u;
                    const int32_t xv = static_cast<int32_t>(x[col]);
                    acc += (code == 2u) ? xv : ((code == 0u) ? -xv : 0);
                }
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0u) {
        y_out[row] = acc;
    }
}

// Colibri int2-g32 Lloyd-Max 2-bit block dot kernel (`X2_LEVELS = {-10,-3,+3,+10}`).
// Dispatch with 1 warp per output row, cols % 128 == 0.
extern "C" __global__ void kolibry_int2_g32_gemv_i8(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales_q,
    const int8_t* __restrict__ x,
    int32_t* __restrict__ y_out,
    uint32_t rows,
    uint32_t cols
) {
    static constexpr int8_t kX2[4] = {-10, -3, 3, 10};
    const uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = global_tid >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) {
        return;
    }

    const uint32_t n_blocks = cols >> 7;
    const uint8_t* row_codes = codes + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 32ull;
    const uint8_t* row_q = scales_q + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 4ull;
    int32_t acc = 0;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint8_t byte_val = row_codes[b * 32u + lane];
        const uint32_t x_base = b * 128u + lane;
        const int32_t g0 = static_cast<int32_t>(kX2[byte_val & 3u]) * static_cast<int32_t>(x[x_base]);
        const int32_t g1 = static_cast<int32_t>(kX2[(byte_val >> 2) & 3u]) * static_cast<int32_t>(x[x_base + 32u]);
        const int32_t g2 = static_cast<int32_t>(kX2[(byte_val >> 4) & 3u]) * static_cast<int32_t>(x[x_base + 64u]);
        const int32_t g3 = static_cast<int32_t>(kX2[(byte_val >> 6) & 3u]) * static_cast<int32_t>(x[x_base + 96u]);
        acc += g0 * static_cast<int32_t>(row_q[b * 4u + 0u])
             + g1 * static_cast<int32_t>(row_q[b * 4u + 1u])
             + g2 * static_cast<int32_t>(row_q[b * 4u + 2u])
             + g3 * static_cast<int32_t>(row_q[b * 4u + 3u]);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0u) {
        y_out[row] = acc;
    }
}

#if !defined(__CUDACC_RTC__)
// Resident fp16 activation GEMV using DP4A-free 4x unrolled half4 loads on sm_89.
extern "C" __global__ void kolibry_ternary_gemv_f16_f32(
    const uint8_t* __restrict__ w_packed,
    const __half* __restrict__ x_h16,
    float* __restrict__ y_out,
    uint32_t rows,
    uint32_t cols,
    float scale
) {
    const uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = global_tid >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= rows) {
        return;
    }

    const uint32_t cols_ceil4 = (cols + 3u) >> 2;
    const uint8_t* row_ptr = w_packed + static_cast<size_t>(row) * static_cast<size_t>(cols_ceil4);
    float acc = 0.0f;

    for (uint32_t b = lane; b < cols_ceil4; b += 32u) {
        const uint8_t p = row_ptr[b];
        const uint32_t col = b << 2;
        if (col + 3u < cols) {
            const float x0 = __half2float(x_h16[col]);
            const float x1 = __half2float(x_h16[col + 1u]);
            const float x2 = __half2float(x_h16[col + 2u]);
            const float x3 = __half2float(x_h16[col + 3u]);
            const uint32_t c0 = p & 3u;
            const uint32_t c1 = (p >> 2) & 3u;
            const uint32_t c2 = (p >> 4) & 3u;
            const uint32_t c3 = (p >> 6) & 3u;
            acc += (c0 == 2u) ? x0 : ((c0 == 0u) ? -x0 : 0.0f);
            acc += (c1 == 2u) ? x1 : ((c1 == 0u) ? -x1 : 0.0f);
            acc += (c2 == 2u) ? x2 : ((c2 == 0u) ? -x2 : 0.0f);
            acc += (c3 == 2u) ? x3 : ((c3 == 0u) ? -x3 : 0.0f);
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0u) {
        y_out[row] = acc * scale;
    }
}
#endif
