#include <metal_stdlib>
using namespace metal;

// Colibri Lloyd-Max int2-g32 4-level integer alphabet.
constant int X2_LEVELS_I[4] = { -10, -3, 3, 10 };

// Branchless SIMD ALU decode + multiply for 4 packed balanced-ternary weights in one byte.
// Encoding LSB-first per 2-bit pair: 0 -> -1, 1 -> 0, 2 -> +1, 3 -> 0.
// Zero constant-cache serialization across divergent SIMD lanes.
inline half4 kolibry_mul_byte_h4(uint b, half4 xv) {
    const uint4 sh = uint4(b, b >> 2u, b >> 4u, b >> 6u);
    const half4 signed_x = select(-xv, xv, bool4(sh & 2u));
    return select(signed_x, half4(0.0h), bool4(sh & 1u));
}

// 1. Exact integer 2-bit ternary GEMV (zero rounding error vs scalar oracle).
// Dispatch: 4 SIMD groups (128 threads) per threadgroup, 1 SIMD group per output row.
kernel void kolibry_ternary_gemv_i8_exact(
    const device uint8_t* w_packed [[buffer(0)]],
    const device int8_t*  x        [[buffer(1)]],
    device int32_t*       y_out    [[buffer(2)]],
    constant uint&        rows     [[buffer(3)]],
    constant uint&        cols     [[buffer(4)]],
    uint                  tgid     [[threadgroup_position_in_grid]],
    uint                  sgitg    [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgitg;
    if (row >= rows) {
        return;
    }

    const uint cols_ceil4 = (cols + 3u) >> 2;
    const device uint8_t* row_ptr = w_packed + ulong(row) * ulong(cols_ceil4);
    int32_t acc = 0;

    for (uint b = lane; b < cols_ceil4; b += 32u) {
        const uint8_t packed = row_ptr[b];
        const uint col_base = b << 2;
        if (col_base + 3u < cols) {
            const uint c0 = packed & 3u;
            const uint c1 = (packed >> 2) & 3u;
            const uint c2 = (packed >> 4) & 3u;
            const uint c3 = (packed >> 6) & 3u;
            const int32_t x0 = int32_t(x[col_base]);
            const int32_t x1 = int32_t(x[col_base + 1u]);
            const int32_t x2 = int32_t(x[col_base + 2u]);
            const int32_t x3 = int32_t(x[col_base + 3u]);
            acc += (c0 == 2u) ? x0 : ((c0 == 0u) ? -x0 : 0);
            acc += (c1 == 2u) ? x1 : ((c1 == 0u) ? -x1 : 0);
            acc += (c2 == 2u) ? x2 : ((c2 == 0u) ? -x2 : 0);
            acc += (c3 == 2u) ? x3 : ((c3 == 0u) ? -x3 : 0);
        } else {
            for (uint k = 0u; k < 4u; ++k) {
                const uint col = col_base + k;
                if (col < cols) {
                    const uint code = (packed >> (k * 2u)) & 3u;
                    const int32_t xv = int32_t(x[col]);
                    acc += (code == 2u) ? xv : ((code == 0u) ? -xv : 0);
                }
            }
        }
    }

    const int32_t sum = simd_sum(acc);
    if (lane == 0u) {
        y_out[row] = sum;
    }
}

// Helper: branchless ALU dot for 4 packed bytes (16 ternary weights) in one uint32 word.
inline float kolibry_alu_word32_dot(uint word, half4 x0, half4 x1, half4 x2, half4 x3) {
    const half4 s0 = kolibry_mul_byte_h4(word, x0) + kolibry_mul_byte_h4(word >> 8u, x1);
    const half4 s1 = kolibry_mul_byte_h4(word >> 16u, x2) + kolibry_mul_byte_h4(word >> 24u, x3);
    const half4 q = s0 + s1;
    return float(q.x + q.y) + float(q.z + q.w);
}

// 2. High-bandwidth resident GEMV using coalesced 32-bit loads + branchless SIMD ALU decode
// and 2-row-per-SIMD-group x reuse (8 output rows per 128-thread threadgroup).
// Supports overwrite (add_residual == 0) or accumulate-in-place (add_residual != 0).
kernel void kolibry_ternary_gemv_lut_f32(
    const device uint8_t* w_packed     [[buffer(0)]],
    const device half*    x_h16        [[buffer(1)]],
    device float*         y_out        [[buffer(2)]],
    constant uint&        rows         [[buffer(3)]],
    constant uint&        cols         [[buffer(4)]],
    constant float&       scale        [[buffer(5)]],
    constant uint&        add_residual [[buffer(6)]],
    uint                  tgid         [[threadgroup_position_in_grid]],
    uint                  sgitg        [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]]
) {
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= rows) {
        return;
    }
    const uint row1 = row0 + 1u;
    const bool has_r1 = (row1 < rows);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if ((cols & 15u) == 0u) {
        const uint n_u32 = cols >> 4u;
        const ulong row_bytes = ulong(cols >> 2u);
        const device uint* r0_u32 = (const device uint*)(w_packed + ulong(row0) * row_bytes);
        const device uint* r1_u32 = has_r1 ? (const device uint*)(w_packed + ulong(row1) * row_bytes) : r0_u32;
        const device half4* x_h4 = (const device half4*)x_h16;
        for (uint i = lane; i < n_u32; i += 32u) {
            const device half4* xp = x_h4 + (i << 2u);
            const half4 x0 = xp[0];
            const half4 x1 = xp[1];
            const half4 x2 = xp[2];
            const half4 x3 = xp[3];
            acc0 += kolibry_alu_word32_dot(r0_u32[i], x0, x1, x2, x3);
            if (has_r1) {
                acc1 += kolibry_alu_word32_dot(r1_u32[i], x0, x1, x2, x3);
            }
        }
    } else {
        const uint cols_ceil4 = (cols + 3u) >> 2u;
        const device uint8_t* r0_b = w_packed + ulong(row0) * ulong(cols_ceil4);
        const device uint8_t* r1_b = has_r1 ? (w_packed + ulong(row1) * ulong(cols_ceil4)) : r0_b;
        for (uint b = lane; b < cols_ceil4; b += 32u) {
            const uint col_base = b << 2u;
            const half4 xv = (col_base + 3u < cols)
                ? half4(x_h16[col_base], x_h16[col_base + 1u], x_h16[col_base + 2u], x_h16[col_base + 3u])
                : half4(
                    (col_base < cols) ? x_h16[col_base] : 0.0h,
                    (col_base + 1u < cols) ? x_h16[col_base + 1u] : 0.0h,
                    (col_base + 2u < cols) ? x_h16[col_base + 2u] : 0.0h,
                    (col_base + 3u < cols) ? x_h16[col_base + 3u] : 0.0h
                );
            const half4 p0 = kolibry_mul_byte_h4(r0_b[b], xv);
            acc0 += float(p0.x + p0.y) + float(p0.z + p0.w);
            if (has_r1) {
                const half4 p1 = kolibry_mul_byte_h4(r1_b[b], xv);
                acc1 += float(p1.x + p1.y) + float(p1.z + p1.w);
            }
        }
    }

    const float t0 = simd_sum(acc0) * scale;
    const float t1 = simd_sum(acc1) * scale;
    if (lane == 0u) {
        if (add_residual != 0u) {
            y_out[row0] += t0;
            if (has_r1) y_out[row1] += t1;
        } else {
            y_out[row0] = t0;
            if (has_r1) y_out[row1] = t1;
        }
    }
}

// 3. Fused Gate + Up ternary ALU projections + SwiGLU activation + fp16 dual-write.
// Shares coalesced half4 x loads across gate and up, and emits half output ready for down projection.
kernel void kolibry_ternary_swiglu_lut_f32(
    const device uint8_t* w_gate     [[buffer(0)]],
    const device uint8_t* w_up       [[buffer(1)]],
    const device half*    x_h16      [[buffer(2)]],
    device half*          out_h16    [[buffer(3)]],
    constant uint&        hidden_dim [[buffer(4)]],
    constant uint&        dim        [[buffer(5)]],
    constant float&       gate_scale [[buffer(6)]],
    constant float&       up_scale   [[buffer(7)]],
    uint                  tgid       [[threadgroup_position_in_grid]],
    uint                  sgitg      [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgitg;
    if (row >= hidden_dim) {
        return;
    }

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((dim & 15u) == 0u) {
        const uint n_u32 = dim >> 4u;
        const ulong row_byte_off = ulong(row) * ulong(dim >> 2u);
        const device uint* g_u32 = (const device uint*)(w_gate + row_byte_off);
        const device uint* u_u32 = (const device uint*)(w_up + row_byte_off);
        const device half4* x_h4 = (const device half4*)x_h16;
        for (uint i = lane; i < n_u32; i += 32u) {
            const device half4* xp = x_h4 + (i << 2u);
            const half4 x0 = xp[0];
            const half4 x1 = xp[1];
            const half4 x2 = xp[2];
            const half4 x3 = xp[3];
            acc_g += kolibry_alu_word32_dot(g_u32[i], x0, x1, x2, x3);
            acc_u += kolibry_alu_word32_dot(u_u32[i], x0, x1, x2, x3);
        }
    } else {
        const uint cols_ceil4 = (dim + 3u) >> 2u;
        const ulong row_byte_off = ulong(row) * ulong(cols_ceil4);
        const device uint8_t* gr = w_gate + row_byte_off;
        const device uint8_t* ur = w_up + row_byte_off;
        for (uint b = lane; b < cols_ceil4; b += 32u) {
            const uint col_base = b << 2u;
            const half4 xv = (col_base + 3u < dim)
                ? half4(x_h16[col_base], x_h16[col_base + 1u], x_h16[col_base + 2u], x_h16[col_base + 3u])
                : half4(
                    (col_base < dim) ? x_h16[col_base] : 0.0h,
                    (col_base + 1u < dim) ? x_h16[col_base + 1u] : 0.0h,
                    (col_base + 2u < dim) ? x_h16[col_base + 2u] : 0.0h,
                    (col_base + 3u < dim) ? x_h16[col_base + 3u] : 0.0h
                );
            const half4 pg = kolibry_mul_byte_h4(gr[b], xv);
            const half4 pu = kolibry_mul_byte_h4(ur[b], xv);
            acc_g += float(pg.x + pg.y) + float(pg.z + pg.w);
            acc_u += float(pu.x + pu.y) + float(pu.z + pu.w);
        }
    }

    const float g = simd_sum(acc_g) * gate_scale;
    const float u = simd_sum(acc_u) * up_scale;
    if (lane == 0u) {
        const float silu_g = g / (1.0f + exp(-g));
        out_h16[row] = half(silu_g * u);
    }
}

// 4. Token embedding lookup into activation buffer x_f32.
kernel void kolibry_embed_lookup_f32(
    const device float* token_emb [[buffer(0)]],
    device float*       x_out     [[buffer(1)]],
    constant uint&      token_id  [[buffer(2)]],
    constant uint&      dim       [[buffer(3)]],
    uint                tid       [[thread_position_in_grid]]
) {
    if (tid < dim) {
        x_out[tid] = token_emb[ulong(token_id) * ulong(dim) + ulong(tid)];
    }
}

// 5. RMSNorm with fp16 output for downstream LUT GEMV kernels.
// Dispatch: 1 threadgroup of 256 threads.
kernel void kolibry_rmsnorm_f32_to_h16(
    const device float* x_in    [[buffer(0)]],
    const device float* norm_w  [[buffer(1)]],
    device half*        out_h16 [[buffer(2)]],
    constant uint&      dim     [[buffer(3)]],
    constant float&     eps     [[buffer(4)]],
    uint                tid     [[thread_index_in_threadgroup]],
    uint                sgitg   [[simdgroup_index_in_threadgroup]],
    uint                lane    [[thread_index_in_simdgroup]]
) {
    threadgroup float s_reduce[8];
    float ss = 0.0f;
    for (uint i = tid; i < dim; i += 256u) {
        const float v = x_in[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0u) {
        s_reduce[sgitg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        const float p = (lane < 8u) ? s_reduce[lane] : 0.0f;
        const float total = simd_sum(p);
        if (lane == 0u) {
            s_reduce[0] = rsqrt(total / float(dim) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = s_reduce[0];
    for (uint i = tid; i < dim; i += 256u) {
        out_h16[i] = half(x_in[i] * inv_rms * norm_w[i]);
    }
}

// 6. RoPE + half-precision KV cache write (halves KV memory bandwidth).
// One thread per frequency pair across total Q + K pairs.
kernel void kolibry_rope_kv_write_f32(
    device float*       q          [[buffer(0)]],
    device float*       k          [[buffer(1)]],
    const device float* v          [[buffer(2)]],
    device half*        k_cache    [[buffer(3)]],
    device half*        v_cache    [[buffer(4)]],
    constant uint&      n_heads    [[buffer(5)]],
    constant uint&      n_kv_heads [[buffer(6)]],
    constant uint&      head_dim   [[buffer(7)]],
    constant uint&      pos        [[buffer(8)]],
    constant uint&      max_seq    [[buffer(9)]],
    constant float&     rope_theta [[buffer(10)]],
    constant uint&      rope_neox  [[buffer(11)]],
    uint                tid        [[thread_position_in_grid]]
) {
    const uint half_hd = head_dim >> 1;
    const uint q_pairs = n_heads * half_hd;
    const uint k_pairs = n_kv_heads * half_hd;
    if (tid >= q_pairs + k_pairs) {
        return;
    }

    if (tid < q_pairs) {
        const uint h = tid / half_hd;
        const uint i = tid % half_hd;
        const float freq = pow(rope_theta, -float(i << 1) / float(head_dim));
        const float angle = float(pos) * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const uint base = h * head_dim;
        const uint i0 = (rope_neox != 0u) ? (base + i) : (base + (i << 1));
        const uint i1 = (rope_neox != 0u) ? (base + i + half_hd) : (base + (i << 1) + 1u);
        const float q0 = q[i0];
        const float q1 = q[i1];
        q[i0] = q0 * c - q1 * s;
        q[i1] = q0 * s + q1 * c;
    } else {
        const uint kt = tid - q_pairs;
        const uint kvh = kt / half_hd;
        const uint i = kt % half_hd;
        const float freq = pow(rope_theta, -float(i << 1) / float(head_dim));
        const float angle = float(pos) * freq;
        const float c = cos(angle);
        const float s = sin(angle);
        const uint base = kvh * head_dim;
        const uint i0 = (rope_neox != 0u) ? (base + i) : (base + (i << 1));
        const uint i1 = (rope_neox != 0u) ? (base + i + half_hd) : (base + (i << 1) + 1u);
        const float k0 = k[i0];
        const float k1 = k[i1];
        const float rk0 = k0 * c - k1 * s;
        const float rk1 = k0 * s + k1 * c;
        k[i0] = rk0;
        k[i1] = rk1;

        const ulong kv_stride = ulong(max_seq) * ulong(head_dim);
        const ulong cache_off = ulong(kvh) * kv_stride + ulong(pos) * ulong(head_dim);
        if (rope_neox != 0u) {
            k_cache[cache_off + i] = half(rk0);
            k_cache[cache_off + i + half_hd] = half(rk1);
            v_cache[cache_off + i] = half(v[i0]);
            v_cache[cache_off + i + half_hd] = half(v[i1]);
        } else {
            k_cache[cache_off + (i << 1)] = half(rk0);
            k_cache[cache_off + (i << 1) + 1u] = half(rk1);
            v_cache[cache_off + (i << 1)] = half(v[i0]);
            v_cache[cache_off + (i << 1) + 1u] = half(v[i1]);
        }
    }
}

// 7. Register-resident online-softmax GQA attention decode emitting half for wo projection.
// Dispatch: n_heads threadgroups of 32 threads (1 SIMD group per query head).
// Supports head_dim <= 256 with zero intermediate score allocation.
kernel void kolibry_gqa_attn_decode_h16(
    const device float* q          [[buffer(0)]],
    const device half*  k_cache    [[buffer(1)]],
    const device half*  v_cache    [[buffer(2)]],
    device half*        attn_h16   [[buffer(3)]],
    constant uint&      n_heads    [[buffer(4)]],
    constant uint&      n_kv_heads [[buffer(5)]],
    constant uint&      head_dim   [[buffer(6)]],
    constant uint&      pos        [[buffer(7)]],
    constant uint&      max_seq    [[buffer(8)]],
    uint                h          [[threadgroup_position_in_grid]],
    uint                lane       [[thread_index_in_simdgroup]]
) {
    if (h >= n_heads) {
        return;
    }

    const uint kv_mul = n_heads / n_kv_heads;
    const uint kvh = h / kv_mul;
    const device float* q_ptr = q + ulong(h) * ulong(head_dim);
    const ulong kv_base = ulong(kvh) * ulong(max_seq) * ulong(head_dim);
    const float inv_sqrt_hd = rsqrt(float(head_dim));

    float q_reg[8];
    float out_reg[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = lane + j * 32u;
        q_reg[j] = (d < head_dim) ? q_ptr[d] : 0.0f;
        out_reg[j] = 0.0f;
    }

    float m_prev = -INFINITY;
    float l_sum = 0.0f;

    for (uint t = 0u; t <= pos; ++t) {
        const ulong off = kv_base + ulong(t) * ulong(head_dim);
        const device half* kt = k_cache + off;
        const device half* vt = v_cache + off;

        float partial_dot = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                partial_dot += q_reg[j] * float(kt[d]);
            }
        }
        const float score = simd_sum(partial_dot) * inv_sqrt_hd;
        const float m_new = max(m_prev, score);
        const float exp_old = (t == 0u) ? 0.0f : exp(m_prev - m_new);
        const float exp_cur = exp(score - m_new);
        l_sum = l_sum * exp_old + exp_cur;

        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint d = lane + j * 32u;
            if (d < head_dim) {
                out_reg[j] = out_reg[j] * exp_old + exp_cur * float(vt[d]);
            }
        }
        m_prev = m_new;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    device half* out_ptr = attn_h16 + ulong(h) * ulong(head_dim);
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint d = lane + j * 32u;
        if (d < head_dim) {
            out_ptr[d] = half(out_reg[j] * inv_l);
        }
    }
}

// 8. Greedy argmax over logits inside single command buffer.
// Dispatch: 1 threadgroup of 256 threads.
kernel void kolibry_argmax_f32(
    const device float* logits     [[buffer(0)]],
    device uint*        out_token  [[buffer(1)]],
    constant uint&      vocab_size [[buffer(2)]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                sgitg      [[simdgroup_index_in_threadgroup]],
    uint                lane       [[thread_index_in_simdgroup]]
) {
    threadgroup float s_vals[8];
    threadgroup uint  s_idxs[8];

    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tid; i < vocab_size; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(best_v, off);
        const uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_vals[sgitg] = best_v;
        s_idxs[sgitg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float v = (lane < 8u) ? s_vals[lane] : -INFINITY;
        uint idx = (lane < 8u) ? s_idxs[lane] : 0u;
        for (ushort off = 4; off > 0; off >>= 1) {
            const float ov = simd_shuffle_down(v, off);
            const uint  oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0u) {
            out_token[0] = idx;
        }
    }
}

// 9. Exact Colibri int2-g32 Lloyd-Max dot GEMV kernel (`X2_LEVELS = {-10, -3, 3, 10}`).
// cols must be a multiple of 128. Dispatch: 128 threads/TG (4 SIMD groups, 1 row per SIMD group).
kernel void kolibry_int2_g32_gemv_i8(
    const device uint8_t* codes    [[buffer(0)]],
    const device uint8_t* scales_q [[buffer(1)]],
    const device int8_t*  x        [[buffer(2)]],
    device int32_t*       y_out    [[buffer(3)]],
    constant uint&        rows     [[buffer(4)]],
    constant uint&        cols     [[buffer(5)]],
    uint                  tgid     [[threadgroup_position_in_grid]],
    uint                  sgitg    [[simdgroup_index_in_threadgroup]],
    uint                  lane     [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgitg;
    if (row >= rows) {
        return;
    }

    const uint n_blocks = cols >> 7;
    const device uint8_t* r_codes = codes + ulong(row) * ulong(n_blocks) * 32ul;
    const device uint8_t* r_q = scales_q + ulong(row) * ulong(n_blocks) * 4ul;
    int32_t acc = 0;

    for (uint b = 0u; b < n_blocks; ++b) {
        const uint8_t byte_val = r_codes[b * 32u + lane];
        const uint x_base = b * 128u + lane;
        const int32_t g0 = X2_LEVELS_I[byte_val & 3u] * int32_t(x[x_base]);
        const int32_t g1 = X2_LEVELS_I[(byte_val >> 2) & 3u] * int32_t(x[x_base + 32u]);
        const int32_t g2 = X2_LEVELS_I[(byte_val >> 4) & 3u] * int32_t(x[x_base + 64u]);
        const int32_t g3 = X2_LEVELS_I[(byte_val >> 6) & 3u] * int32_t(x[x_base + 96u]);
        const device uint8_t* q = r_q + b * 4u;
        acc += g0 * int32_t(q[0]) + g1 * int32_t(q[1]) + g2 * int32_t(q[2]) + g3 * int32_t(q[3]);
    }

    const int32_t sum = simd_sum(acc);
    if (lane == 0u) {
        y_out[row] = sum;
    }
}

// 10. GGML Q4_K (144 B / 256 elements) resident Metal GEMV over half activations.
struct KolibryBlockQ4K {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

inline void kolibry_q4k_scale_min(uint j, const device uint8_t* scales, thread uint8_t& sc, thread uint8_t& mn) {
    if (j < 4u) {
        sc = scales[j] & 63u;
        mn = scales[j + 4u] & 63u;
    } else {
        sc = (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6) << 4);
        mn = (scales[j + 4u] >> 4) | ((scales[j] >> 6) << 4);
    }
}

kernel void kolibry_q4k_gemv_f32(
    const device KolibryBlockQ4K* w_q4k [[buffer(0)]],
    const device half*            x_h16 [[buffer(1)]],
    device float*                 y_out [[buffer(2)]],
    constant uint&                rows  [[buffer(3)]],
    constant uint&                cols  [[buffer(4)]],
    uint                          tgid  [[threadgroup_position_in_grid]],
    uint                          sgitg [[simdgroup_index_in_threadgroup]],
    uint                          lane  [[thread_index_in_simdgroup]]
) {
    const uint row = tgid * 4u + sgitg;
    if (row >= rows) {
        return;
    }

    const uint n_blocks = cols >> 8;
    const device KolibryBlockQ4K* rb = w_q4k + ulong(row) * ulong(n_blocks);
    float acc = 0.0f;

    // 32 lanes handle l = 0..31 in every 256-element block.
    for (uint b = 0u; b < n_blocks; ++b) {
        const float d = float(rb[b].d);
        const float dmin = float(rb[b].dmin);
        const device uint8_t* sc = rb[b].scales;
        const device uint8_t* qs = rb[b].qs;
        const device half* xb = x_h16 + b * 256u;
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uint8_t sc0, mn0, sc1, mn1;
            kolibry_q4k_scale_min(chunk * 2u, sc, sc0, mn0);
            kolibry_q4k_scale_min(chunk * 2u + 1u, sc, sc1, mn1);
            const uint8_t qbyte = qs[chunk * 32u + lane];
            const float xv0 = float(xb[chunk * 64u + lane]);
            const float xv1 = float(xb[chunk * 64u + 32u + lane]);
            const float q0 = float(qbyte & 0x0Fu);
            const float q1 = float(qbyte >> 4);
            acc += (d * float(sc0) * q0 - dmin * float(mn0)) * xv0
                 + (d * float(sc1) * q1 - dmin * float(mn1)) * xv1;
        }
    }

    const float total = simd_sum(acc);
    if (lane == 0u) {
        y_out[row] = total;
    }
}

// 11. Branchless SIMD ALU decode for 1.6-bpw omnispherepop `pack5` byte (0..=242 -> 5 trits).
// Uses exact unsigned reciprocal divide `(v * 171u) >> 9u == v / 3u` for all v <= 511.
inline float kolibry_pack5_byte_dot(uint v, half4 x03, half x4) {
    const uint q0 = (v  * 171u) >> 9u; const half t0 = half(int(v  - q0 * 3u) - 1);
    const uint q1 = (q0 * 171u) >> 9u; const half t1 = half(int(q0 - q1 * 3u) - 1);
    const uint q2 = (q1 * 171u) >> 9u; const half t2 = half(int(q1 - q2 * 3u) - 1);
    const uint q3 = (q2 * 171u) >> 9u; const half t3 = half(int(q2 - q3 * 3u) - 1);
    const half t4 = half(int(q3) - 1);
    const half4 w = half4(t0, t1, t2, t3) * x03;
    return float(w.x + w.y) + float(w.z + w.w) + float(t4 * x4);
}

// 2-row per SIMD group (`8` rows / 128-thread TG) `pack5` ternary GEMV supporting overwrite or
// additive diff patching (`add_residual != 0`) for 1.58-bit GRPO ΔW overlays.
kernel void kolibry_pack5_gemv_f32(
    const device uint8_t* w_pack5      [[buffer(0)]],
    const device half*    x_h16        [[buffer(1)]],
    device float*         y_out        [[buffer(2)]],
    constant uint&        rows         [[buffer(3)]],
    constant uint&        cols         [[buffer(4)]],
    constant float&       scale        [[buffer(5)]],
    constant uint&        add_residual [[buffer(6)]],
    uint                  tgid         [[threadgroup_position_in_grid]],
    uint                  sgitg        [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]]
) {
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= rows) {
        return;
    }
    const uint row1 = row0 + 1u;
    const bool has_r1 = (row1 < rows);

    const uint full_bytes = cols / 5u;
    const uint row_bytes = (cols + 4u) / 5u;
    const device uint8_t* r0 = w_pack5 + ulong(row0) * ulong(row_bytes);
    const device uint8_t* r1 = has_r1 ? (w_pack5 + ulong(row1) * ulong(row_bytes)) : r0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = lane; b < full_bytes; b += 32u) {
        const uint col_base = b * 5u;
        const half4 x03 = half4(
            x_h16[col_base],
            x_h16[col_base + 1u],
            x_h16[col_base + 2u],
            x_h16[col_base + 3u]
        );
        const half x4 = x_h16[col_base + 4u];
        acc0 += kolibry_pack5_byte_dot(r0[b], x03, x4);
        if (has_r1) {
            acc1 += kolibry_pack5_byte_dot(r1[b], x03, x4);
        }
    }

    if (full_bytes < row_bytes && lane == 0u) {
        const uint col_base = full_bytes * 5u;
        const uint rem = cols - col_base;
        uint v0 = r0[full_bytes];
        uint v1 = has_r1 ? r1[full_bytes] : 0u;
        for (uint k = 0u; k < rem; ++k) {
            const half xv = x_h16[col_base + k];
            const uint q0 = (v0 * 171u) >> 9u;
            acc0 += float(half(int(v0 - q0 * 3u) - 1) * xv);
            v0 = q0;
            if (has_r1) {
                const uint q1 = (v1 * 171u) >> 9u;
                acc1 += float(half(int(v1 - q1 * 3u) - 1) * xv);
                v1 = q1;
            }
        }
    }

    const float s0 = simd_sum(acc0) * scale;
    const float s1 = simd_sum(acc1) * scale;
    if (lane == 0u) {
        if (add_residual != 0u) {
            y_out[row0] += s0;
            if (has_r1) y_out[row1] += s1;
        } else {
            y_out[row0] = s0;
            if (has_r1) y_out[row1] = s1;
        }
    }
}

// 12. Mechanistic activation steering (`x += alpha * steer_vec`, e.g. L22 α=2.0).
kernel void kolibry_steer_add_f32(
    device float*       x         [[buffer(0)]],
    const device float* steer_vec [[buffer(1)]],
    constant uint&      dim       [[buffer(2)]],
    constant float&     alpha     [[buffer(3)]],
    uint                tid       [[thread_position_in_grid]]
) {
    if (tid < dim) {
        x[tid] += alpha * steer_vec[tid];
    }
}
