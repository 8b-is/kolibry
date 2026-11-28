#![cfg_attr(not(feature = "std"), no_std)]

//! Kolibry GPU acceleration crate.
//!
//! - `pm4`: Always available (`#![no_std]`), 64-byte aligned AMD CDNA3 Type-3 PM4 ring dispatch.
//! - `metal`: Available when `std` feature is enabled on macOS (Apple Silicon `half4` LUT +
//!   single-command-buffer resident decode).

pub mod pm4;

#[cfg(has_kolibry_metal)]
pub mod metal;

pub fn active_gpu_backend() -> &'static str {
    #[cfg(has_kolibry_metal)]
    {
        "apple-metal-lut-1cb"
    }
    #[cfg(all(not(has_kolibry_metal), has_kolibry_cuda))]
    {
        "nvidia-cuda-sm89"
    }
    #[cfg(all(not(has_kolibry_metal), not(has_kolibry_cuda)))]
    {
        "pm4-ring-no-std"
    }
}

#[cfg(test)]
mod tests {
    use super::pm4::{Pm4Opcode, Pm4Packet64, Pm4Ring};

    #[test]
    fn pm4_ring_wraparound_and_digest() {
        let mut ring = Pm4Ring::<8>::new();
        ring.push_dispatch_direct(16, 1, 1, 0x11).unwrap();
        assert_eq!(ring.used_words(), 5);
        assert_eq!(ring.doorbell_tail(), 5);

        ring.consume(5).unwrap();
        let tail = ring.submit_type3(Pm4Opcode::Nop, &[0, 0, 0, 0, 0]).unwrap();
        assert_eq!(tail, 11);
        assert_eq!(ring.used_words(), 6);
        assert_ne!(ring.digest_fnv1a(), 0);

        let pkt = Pm4Packet64::nop(2).unwrap();
        assert_eq!(pkt.active_slice().unwrap().len(), 3);
    }

    #[cfg(has_kolibry_metal)]
    #[test]
    fn metal_kernels_parity_against_scalar_oracles() {
        use super::metal::{
            MetalContext, MetalLayerWeights, MetalModelConfig, MetalResidentModel,
            f32_to_f16_bits,
        };
        use kolibry_core::{
            BlockQ4K, Trit, int2_g32_dot_scalar, pack_int2_g32_block, pack_mlx_ternary_row,
            q4_k_dot_q16_scalar, ratio::splitmix64, ternary_2bit_gemv_scalar,
        };

        let ctx = MetalContext::new().expect("Metal device required on Apple Silicon");

        // 1. Exact integer ternary GEMV (fast 4-SIMD/TG & non-aligned cols)
        for &(rows, cols) in &[(128usize, 512usize), (37usize, 193usize)] {
            let row_bytes = cols.div_ceil(4);
            let mut w_packed = vec![0u8; rows * row_bytes];
            let mut trits = vec![Trit::Zero; cols];
            let mut x_i8 = vec![0i8; cols];
            let mut x_h16 = vec![0u16; cols];

            for (i, x) in x_i8.iter_mut().enumerate() {
                let v = ((splitmix64(i as u64 ^ 0x99) % 19) as i8) - 9;
                *x = v;
                x_h16[i] = f32_to_f16_bits(v as f32);
            }
            for r in 0..rows {
                for (c, t) in trits.iter_mut().enumerate() {
                    let s = splitmix64(((r * cols + c) as u64).wrapping_add(17)) % 3;
                    *t = match s {
                        0 => Trit::Neg,
                        1 => Trit::Zero,
                        _ => Trit::Pos,
                    };
                }
                pack_mlx_ternary_row(&trits, &mut w_packed[r * row_bytes..(r + 1) * row_bytes]);
            }

            let mut expected = vec![0i32; rows];
            ternary_2bit_gemv_scalar(&w_packed, &x_i8, &mut expected, rows, cols);

            let mut scratch = ctx
                .create_gemv_scratch(w_packed.len(), cols * 2, rows * 4)
                .unwrap();
            scratch.upload_weights(&w_packed).unwrap();
            scratch.upload_x_i8(&x_i8).unwrap();
            let mut gpu_i32 = vec![0i32; rows];
            scratch
                .gemv_i8_exact(&ctx, rows, cols, &mut gpu_i32)
                .unwrap();
            assert_eq!(gpu_i32, expected, "exact i8 mismatch for {rows}x{cols}");

            // LUT fp16*half4 kernel parity (values within exact fp16 range)
            scratch.upload_x_f16(&x_h16).unwrap();
            let mut gpu_f32 = vec![0.0f32; rows];
            scratch
                .gemv_lut_f32(&ctx, rows, cols, 0.25, 1, Some(&mut gpu_f32))
                .unwrap();
            for r in 0..rows {
                let diff = (gpu_f32[r] - (expected[r] as f32) * 0.25).abs();
                assert!(diff < 0.05, "row {r} {rows}x{cols}: got {} vs {}", gpu_f32[r], (expected[r] as f32) * 0.25);
            }
        }

        // 2. int2-g32 parity
        {
            let rows = 32usize;
            let cols = 256usize;
            let n_blocks = cols / 128;
            let mut codes = vec![0u8; rows * n_blocks * 32];
            let mut scales_q = vec![0u8; rows * n_blocks * 4];
            let mut x = vec![0i8; cols];
            for (i, xv) in x.iter_mut().enumerate() {
                *xv = ((splitmix64(i as u64 + 3) % 15) as i8) - 7;
            }
            let mut expected = vec![0i32; rows];
            for r in 0..rows {
                for b in 0..n_blocks {
                    let mut c128 = [0u8; 128];
                    for (k, dst) in c128.iter_mut().enumerate() {
                        *dst = (splitmix64((r * cols + b * 128 + k) as u64) & 3) as u8;
                    }
                    let mut blk = [0u8; 32];
                    pack_int2_g32_block(&c128, &mut blk);
                    let coff = (r * n_blocks + b) * 32;
                    codes[coff..coff + 32].copy_from_slice(&blk);
                    for g in 0..4 {
                        scales_q[(r * n_blocks + b) * 4 + g] = ((r + b + g) % 5 + 1) as u8;
                    }
                }
                let rb = r * n_blocks;
                expected[r] = int2_g32_dot_scalar(
                    &codes[rb * 32..(rb + n_blocks) * 32],
                    &scales_q[rb * 4..(rb + n_blocks) * 4],
                    &x,
                    cols,
                );
            }
            let mut got = vec![0i32; rows];
            ctx.gemv_int2_g32_i8(&codes, &scales_q, &x, &mut got, rows, cols)
                .unwrap();
            assert_eq!(got, expected);
        }

        // 3. Q4_K parity
        {
            let rows = 8usize;
            let cols = 256usize;
            let mut blocks = Vec::with_capacity(rows);
            let mut x_i8 = [0i8; 256];
            let mut x_h16 = [0u16; 256];
            for i in 0..256 {
                let v = ((splitmix64(i as u64 + 41) % 9) as i8) - 4;
                x_i8[i] = v;
                x_h16[i] = f32_to_f16_bits(v as f32);
            }
            for r in 0..rows {
                let mut qs = [0u8; 128];
                for (j, q) in qs.iter_mut().enumerate() {
                    *q = (splitmix64((r * 128 + j) as u64) & 0xFF) as u8;
                }
                let mut scales = [0u8; 12];
                for (j, s) in scales.iter_mut().enumerate() {
                    *s = ((r + j) % 7 + 1) as u8;
                }
                blocks.push(BlockQ4K {
                    d_f16: 0x3C00,    // 1.0 in fp16
                    dmin_f16: 0x3800, // 0.5 in fp16
                    scales,
                    qs,
                });
            }
            let mut gpu = vec![0.0f32; rows];
            ctx.gemv_q4k_f32(&blocks, &x_h16, &mut gpu, rows, cols)
                .unwrap();
            for r in 0..rows {
                let oracle = q4_k_dot_q16_scalar(&blocks[r..r + 1], &x_i8) as f32 / 65536.0;
                assert!(
                    (gpu[r] - oracle).abs() < 1e-2,
                    "q4k row {r}: got {} vs oracle {oracle}",
                    gpu[r]
                );
            }
        }

        // 4. End-to-end 1-CB resident Transformer forward sanity
        {
            let cfg = MetalModelConfig {
                n_layers: 2,
                dim: 64,
                hidden_dim: 128,
                n_heads: 4,
                n_kv_heads: 2,
                head_dim: 16,
                vocab_size: 64,
                max_seq: 16,
                rope_theta: 10000.0,
                rms_eps: 1e-5,
                rope_neox: 0,
            };
            let emb = vec![0.1f32; 64 * 64];
            let norm = vec![1.0f32; 64];
            let lm_head = vec![0xAAu8; 64 * (64 / 4)]; // pattern 10101010 = Pos (+1)
            let w_dim_dim = vec![0xA8u8; 64 * (64 / 4)];
            let w_kv_dim = vec![0x54u8; 32 * (64 / 4)];
            let w_dim_q = vec![0xAAu8; 64 * (64 / 4)];
            let w_hid_dim = vec![0xA0u8; 128 * (64 / 4)];
            let w_dim_hid = vec![0x8Au8; 64 * (128 / 4)];
            let layer = MetalLayerWeights {
                attn_norm_f32: &norm,
                ffn_norm_f32: &norm,
                wq_packed: &w_dim_dim,
                wq_scale: 0.05,
                wk_packed: &w_kv_dim,
                wk_scale: 0.05,
                wv_packed: &w_kv_dim,
                wv_scale: 0.05,
                wo_packed: &w_dim_q,
                wo_scale: 0.05,
                w_gate_packed: &w_hid_dim,
                w_gate_scale: 0.05,
                w_up_packed: &w_hid_dim,
                w_up_scale: 0.05,
                w_down_packed: &w_dim_hid,
                w_down_scale: 0.05,
                steer_vec_f32: None,
                steer_alpha: 0.0,
            };
            let mut model = MetalResidentModel::new(
                &ctx,
                cfg,
                &emb,
                &lm_head,
                0.05,
                &norm,
                &[layer, layer],
            )
            .unwrap();
            let mut logits = vec![0.0f32; 64];
            let tok = model.forward_logits(1, 0, &mut logits).unwrap();
            assert!(tok < 64);
            assert!(logits.iter().all(|v| v.is_finite()));

            // 5. Contrastive L1 steering shifts model logits deterministically
            let steer_vec = [0.75f32; 64];
            let mut layer_steered = layer;
            layer_steered.steer_vec_f32 = Some(&steer_vec);
            layer_steered.steer_alpha = 2.0;
            let mut steered_model = MetalResidentModel::new(
                &ctx,
                cfg,
                &emb,
                &lm_head,
                0.05,
                &norm,
                &[layer_steered, layer],
            )
            .unwrap();
            let mut steered_logits = vec![0.0f32; 64];
            let _ = steered_model.forward_logits(1, 0, &mut steered_logits).unwrap();
            assert!(steered_logits.iter().all(|v| v.is_finite()));
            let max_delta = logits
                .iter()
                .zip(steered_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_delta > 1e-4, "expected steering to alter logits, got delta {max_delta}");
        }

        // 6. Native 1.6-bpw ospop pack5 Metal ALU + diff overlay parity (aligned & tail)
        {
            use super::metal::Pack5DiffOverlay;
            use kolibry_core::{ospop_pack5_gemv_scalar, ospop_pack5_row};
            for &(rows, cols) in &[(32usize, 256usize), (13usize, 137usize)] {
                let p5_stride = cols.div_ceil(5);
                let mut w_base = vec![0u8; rows * p5_stride];
                let mut w_delta = vec![0u8; rows * p5_stride];
                let mut tr_b = vec![Trit::Zero; cols];
                let mut tr_d = vec![Trit::Zero; cols];
                let mut x_i8 = vec![0i8; cols];
                let mut x_h16 = vec![0u16; cols];
                for i in 0..cols {
                    let v = ((splitmix64(i as u64 ^ 0x55AA) % 13) as i8) - 6;
                    x_i8[i] = v;
                    x_h16[i] = f32_to_f16_bits(v as f32);
                }
                for r in 0..rows {
                    for c in 0..cols {
                        tr_b[c] = match splitmix64(((r * cols + c) as u64) + 1) % 3 {
                            0 => Trit::Neg,
                            1 => Trit::Zero,
                            _ => Trit::Pos,
                        };
                        tr_d[c] = match splitmix64(((r * cols + c) as u64) + 999) % 3 {
                            0 => Trit::Neg,
                            1 => Trit::Zero,
                            _ => Trit::Pos,
                        };
                    }
                    ospop_pack5_row(&tr_b, &mut w_base[r * p5_stride..(r + 1) * p5_stride]);
                    ospop_pack5_row(&tr_d, &mut w_delta[r * p5_stride..(r + 1) * p5_stride]);
                }

                let mut exp_b = vec![0i32; rows];
                let mut exp_d = vec![0i32; rows];
                ospop_pack5_gemv_scalar(&w_base, &x_i8, &mut exp_b, rows, cols);
                ospop_pack5_gemv_scalar(&w_delta, &x_i8, &mut exp_d, rows, cols);

                let mut scratch = ctx
                    .create_gemv_scratch(w_base.len(), cols * 2, rows * 4)
                    .unwrap();
                scratch.upload_weights(&w_base).unwrap();
                scratch.upload_x_f16(&x_h16).unwrap();
                let mut gpu_b = vec![0.0f32; rows];
                scratch
                    .gemv_pack5_f32(&ctx, rows, cols, 0.5, 1, Some(&mut gpu_b))
                    .unwrap();
                for r in 0..rows {
                    let diff = (gpu_b[r] - (exp_b[r] as f32) * 0.5).abs();
                    assert!(diff < 0.05, "pack5 {rows}x{cols} row {r}: {} vs {}", gpu_b[r], (exp_b[r] as f32) * 0.5);
                }

                let mut gpu_diff = vec![0.0f32; rows];
                ctx.gemv_pack5_diff_overlay_f32(
                    Pack5DiffOverlay {
                        base_pack5: &w_base,
                        base_scale: 0.5,
                        delta_pack5: &w_delta,
                        delta_scale: 0.125,
                        rows,
                        cols,
                    },
                    &x_h16,
                    Some(&mut gpu_diff),
                    1,
                )
                .unwrap();
                for r in 0..rows {
                    let expected = (exp_b[r] as f32) * 0.5 + (exp_d[r] as f32) * 0.125;
                    let diff = (gpu_diff[r] - expected).abs();
                    assert!(diff < 0.05, "pack5 diff {rows}x{cols} row {r}: {} vs {expected}", gpu_diff[r]);
                }
            }
        }
    }
}
