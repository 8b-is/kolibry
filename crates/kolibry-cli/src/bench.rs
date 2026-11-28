use std::path::Path;
use std::time::Instant;

use kolibry_asm::{active_isa_name, int2_g32_dot, pack5_ternary_gemv, ternary_2bit_gemv};
use kolibry_core::{
    Trit, ospop_pack5_gemv_scalar, ospop_pack5_row, pack_mlx_ternary_row, ratio::splitmix64,
    ternary_2bit_gemv_scalar,
};
use kolibry_gguf::{ReadAt, inspect_gguf};
use kolibry_gpu::active_gpu_backend;
use kolibry_tier::{ExpertKey, TieredExpertStore, route_topk_q16};

#[cfg(target_os = "macos")]
use kolibry_gpu::metal::{MetalContext, MetalResidentModel, Pack5DiffOverlay, f32_to_f16_bits};

use crate::model::{
    CpuScratch, KolibryModel, ModelConfig, PosixFileReader, TernaryMatrix, forward_cpu_token,
};
use crate::pool::RowThreadPool;

pub fn run_benchmarks(threads: usize, gguf_override: Option<&Path>, quick: bool) {
    let pool = RowThreadPool::new(threads);
    println!("========================================================================");
    println!(" Kolibry Inference Benchmark Suite (Pure ASM + #![no_std] Rust + Metal)");
    println!("========================================================================");
    println!(" CPU ISA Backend : {}", active_isa_name());
    println!(" GPU Backend     : {}", active_gpu_backend());
    println!(" CPU Worker Pool : {} threads", pool.thread_count());

    #[cfg(target_os = "macos")]
    let metal_ctx = match MetalContext::new() {
        Ok(c) => {
            println!(
                " Metal Device    : {} (max working set {:.2} GiB)",
                c.device_name(),
                (c.max_working_set_bytes() as f64) / (1024.0 * 1024.0 * 1024.0)
            );
            Some(c)
        }
        Err(e) => {
            println!(" Metal Device    : unavailable ({e})");
            None
        }
    };

    #[cfg(target_os = "macos")]
    bench_isolated_gemv(&pool, metal_ctx.as_ref(), quick);
    #[cfg(not(target_os = "macos"))]
    bench_isolated_gemv(&pool, quick);

    bench_tiered_gguf(gguf_override, quick);

    #[cfg(target_os = "macos")]
    bench_transformers(&pool, metal_ctx.as_ref(), quick);
    #[cfg(not(target_os = "macos"))]
    bench_transformers(&pool, quick);

    #[cfg(target_os = "macos")]
    bench_ospop_pack5_and_steering(&pool, metal_ctx.as_ref(), quick);
    #[cfg(not(target_os = "macos"))]
    bench_ospop_pack5_and_steering(&pool, quick);
}

fn bench_isolated_gemv(
    pool: &RowThreadPool,
    #[cfg(target_os = "macos")] metal_ctx: Option<&MetalContext>,
    quick: bool,
) {
    println!("\n--- Part A: Isolated 2-Bit Ternary GEMV Bandwidth & Parity ---");
    println!(
        " {:<13} {:>9} | {:>9} {:>7} | {:>9} {:>7} | {:>9} {:>7} | {:>10} {:>7}",
        "Shape", "Wt MB", "Scalar", "GB/s", "ASM-1T", "GB/s", "ASM-NT", "GB/s", "Metal-LUT", "GB/s"
    );
    println!(" {}", "-".repeat(106));

    let shapes = [
        (2048usize, 2048usize, if quick { 10u32 } else { 40u32 }),
        (6144, 2048, if quick { 8 } else { 25 }),
        (11008, 4096, if quick { 6 } else { 15 }),
        (32000, 4096, if quick { 5 } else { 12 }),
    ];

    for &(rows, cols, iters) in &shapes {
        let w = TernaryMatrix::synthetic(rows, cols, 0.25, 0xBEEF_0001 + rows as u64);
        let weight_bytes = w.packed.len();
        let weight_mb = (weight_bytes as f64) / (1024.0 * 1024.0);

        let mut x_i8 = vec![0i8; cols];
        #[cfg(target_os = "macos")]
        let mut x_h16 = vec![0u16; cols];
        for c in 0..cols {
            let v = ((splitmix64(c as u64 ^ 0x1357) % 15) as i8) - 7;
            x_i8[c] = v;
            #[cfg(target_os = "macos")]
            {
                x_h16[c] = f32_to_f16_bits(v as f32);
            }
        }

        let mut y_scalar = vec![0i32; rows];
        let mut y_asm1 = vec![0i32; rows];
        let mut y_asm_n = vec![0i32; rows];

        // Warmup + verify exact parity
        ternary_2bit_gemv_scalar(&w.packed, &x_i8, &mut y_scalar, rows, cols);
        ternary_2bit_gemv(&w.packed, &x_i8, &mut y_asm1, rows, cols);
        assert_eq!(y_scalar, y_asm1, "ASM-1T parity failed for {rows}x{cols}");

        let row_bytes = cols.div_ceil(4);
        let run_mt = |y_out: &mut [i32]| {
            let ptr = y_out.as_mut_ptr() as usize;
            pool.parallel_rows(rows, &|r0, r1| {
                let slice =
                    unsafe { core::slice::from_raw_parts_mut((ptr as *mut i32).add(r0), r1 - r0) };
                ternary_2bit_gemv(
                    &w.packed[r0 * row_bytes..r1 * row_bytes],
                    &x_i8,
                    slice,
                    r1 - r0,
                    cols,
                );
            });
        };
        run_mt(&mut y_asm_n);
        assert_eq!(y_scalar, y_asm_n, "ASM-NT parity failed for {rows}x{cols}");

        // Scalar timing (1 iter for huge shapes to stay fast)
        let sc_iters = if rows * cols > 16_000_000 { 1 } else { 3 };
        let t0 = Instant::now();
        for _ in 0..sc_iters {
            ternary_2bit_gemv_scalar(&w.packed, &x_i8, &mut y_scalar, rows, cols);
            std::hint::black_box(&y_scalar);
        }
        let sc_us = t0.elapsed().as_secs_f64() * 1e6 / (sc_iters as f64);

        // ASM 1T timing
        let t1 = Instant::now();
        for _ in 0..iters {
            ternary_2bit_gemv(&w.packed, &x_i8, &mut y_asm1, rows, cols);
            std::hint::black_box(&y_asm1);
        }
        let a1_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        // ASM NT timing
        let t2 = Instant::now();
        for _ in 0..iters {
            run_mt(&mut y_asm_n);
            std::hint::black_box(&y_asm_n);
        }
        let an_us = t2.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let sc_gbs = (weight_bytes as f64) / (sc_us * 1e3);
        let a1_gbs = (weight_bytes as f64) / (a1_us * 1e3);
        let an_gbs = (weight_bytes as f64) / (an_us * 1e3);

        #[cfg(target_os = "macos")]
        let (gpu_us_str, gpu_gbs_str) = if let Some(ctx) = metal_ctx {
            let mut scratch = ctx
                .create_gemv_scratch(w.packed.len(), cols * 2, rows * 4)
                .expect("metal scratch alloc");
            scratch.upload_weights(&w.packed).unwrap();
            scratch.upload_x_i8(&x_i8).unwrap();
            let mut y_exact = vec![0i32; rows];
            scratch
                .gemv_i8_exact(ctx, rows, cols, &mut y_exact)
                .unwrap();
            assert_eq!(y_scalar, y_exact, "Metal i8 exact parity failed");

            scratch.upload_x_f16(&x_h16).unwrap();
            let mut y_f32 = vec![0.0f32; rows];
            scratch
                .gemv_lut_f32(ctx, rows, cols, 0.25, 1, Some(&mut y_f32))
                .unwrap();
            // Warmup batch
            scratch
                .gemv_lut_f32(ctx, rows, cols, 0.25, 2, None)
                .unwrap();
            let batch_iters = 20u32;
            let tg = Instant::now();
            scratch
                .gemv_lut_f32(ctx, rows, cols, 0.25, batch_iters, None)
                .unwrap();
            let gpu_us = tg.elapsed().as_secs_f64() * 1e6 / (batch_iters as f64);
            let gpu_gbs = (weight_bytes as f64) / (gpu_us * 1e3);
            (format!("{gpu_us:>7.1}us"), format!("{gpu_gbs:>7.1}"))
        } else {
            ("      n/a".into(), "    n/a".into())
        };

        #[cfg(not(target_os = "macos"))]
        let (gpu_us_str, gpu_gbs_str) = ("      n/a".to_string(), "    n/a".to_string());

        println!(
            " {:<13} {:>7.2}MB | {:>7.1}us {:>7.1} | {:>7.1}us {:>7.1} | {:>7.1}us {:>7.1} | {:>10} {:>7}",
            format!("{rows}x{cols}"),
            weight_mb,
            sc_us,
            sc_gbs,
            a1_us,
            a1_gbs,
            an_us,
            an_gbs,
            gpu_us_str,
            gpu_gbs_str
        );
    }
}

#[derive(Copy, Clone, Debug)]
struct ExpertTensorSlice {
    offset: u64,
    byte_len: u64,
}

fn parse_layer_idx_from_name(name: &str) -> Option<u16> {
    let rest = name.strip_prefix("blk.")?;
    let end = rest.find('.')?;
    let idx: u16 = rest[..end].parse().ok()?;
    if rest[end..].starts_with(".ffn_gate_exps.weight") {
        Some(idx)
    } else {
        None
    }
}

fn bench_tiered_gguf(gguf_override: Option<&Path>, quick: bool) {
    let default_path = Path::new(
        "/Users/peterlodri/.ollama/models/.studio_links/5671bebc89/qwen3.6-35b-a3b-coding-mtp-q4_K_M.gguf",
    );
    let path = gguf_override.unwrap_or(default_path);

    println!("\n--- Part B: Real 3-Tier Expert Caching + POSIX pread Streaming (GGUF) ---");
    if !path.exists() {
        println!(" Skipped: GGUF model not present at {}", path.display());
        return;
    }

    let reader = match PosixFileReader::open(path) {
        Ok(r) => r,
        Err(e) => {
            println!(" Skipped: open failed ({e})");
            return;
        }
    };

    let mut exps_layers = [ExpertTensorSlice {
        offset: 0,
        byte_len: 0,
    }; 64];
    let mut found_layers = 0usize;
    let summary = match inspect_gguf(
        &reader,
        Some(|meta: &kolibry_gguf::GgufTensorMeta| {
            let name = core::str::from_utf8(&meta.name[..meta.name_len]).unwrap_or("");
            if let Some(lidx) = parse_layer_idx_from_name(name)
                && (lidx as usize) < exps_layers.len()
            {
                exps_layers[lidx as usize] = ExpertTensorSlice {
                    offset: meta.rel_offset,
                    byte_len: meta.byte_len,
                };
                found_layers = found_layers.max(lidx as usize + 1);
            }
        }),
    ) {
        Ok(s) => s,
        Err(e) => {
            println!(" Skipped: GGUF parse failed ({e})");
            return;
        }
    };

    let n_layers = found_layers.min(summary.block_count as usize);
    let experts_per_layer = (summary.expert_count as usize).clamp(1, 256);
    let top_k = (summary.expert_used_count as usize).clamp(1, 8);
    if n_layers == 0 || exps_layers[0].byte_len == 0 {
        println!(" Skipped: no ffn_gate_exps tensors in {}", path.display());
        return;
    }

    let expert_bytes = exps_layers[0].byte_len / (experts_per_layer as u64);
    let mut store = Box::new(TieredExpertStore::<1536, 2560, 16384>::new(
        experts_per_layer,
        expert_bytes,
        128,
    ));
    let mut io_buf = vec![0u8; expert_bytes as usize];

    let tokens = if quick { 32usize } else { 96usize };
    let mut logits_q16 = vec![0i32; experts_per_layer];
    let mut top_ids = [0u16; 8];
    let mut top_w = [0i32; 8];
    let mut prev_top0 = vec![0usize; n_layers];

    let t0 = Instant::now();
    for tok in 0..tokens {
        for layer in 0..n_layers {
            // Coding workload distribution: strong attractor subset + Markov state continuity + tail
            let state_bias = prev_top0[layer];
            for (e, slot) in logits_q16.iter_mut().enumerate() {
                let cluster_hit = if (e ^ state_bias) < 32 { 180_000 } else { 0 };
                let core_code_expert = if e < 48 { 220_000 } else { 0 };
                let noise = ((splitmix64(((tok * n_layers + layer) * 313 + e) as u64) & 0xFFFF)
                    as i32)
                    << 2;
                *slot = cluster_hit + core_code_expert + noise;
            }
            let k_chosen = route_topk_q16::<8>(&logits_q16, top_k, &mut top_ids, &mut top_w);
            prev_top0[layer] = top_ids[0] as usize;

            for &exp_id in &top_ids[..k_chosen] {
                let key = ExpertKey {
                    layer: layer as u16,
                    expert: exp_id,
                };
                let cold_before = store.stats().cold_misses;
                let lease = store.acquire(key).expect("store acquire");
                if store.stats().cold_misses > cold_before {
                    let file_off = summary.data_offset
                        + exps_layers[layer].offset
                        + (exp_id as u64) * expert_bytes;
                    reader
                        .read_at(file_off, &mut io_buf)
                        .expect("real pread cold miss");
                    std::hint::black_box(io_buf[0]);
                }
                store.release(lease);
            }
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let st = store.stats();
    let hit_pct = (st.hit_rate_bps() as f64) / 100.0;
    let streamed_mib = (st.bytes_streamed_cold as f64) / (1024.0 * 1024.0);
    println!(
        " File            : {} ({} layers, {} experts/layer, top-{}, {:.1} KiB/exp)",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("gguf"),
        n_layers,
        experts_per_layer,
        top_k,
        (expert_bytes as f64) / 1024.0
    );
    println!(
        " Tier Stats      : {} reqs | Hot {} | Warm {} | Cold pread {} | Hit {:.2}% | {:.1} MiB read",
        st.requests,
        st.hot_hits,
        st.warm_hits,
        st.cold_misses,
        hit_pct,
        streamed_mib
    );
    println!(
        " Tier+pread Rate : {:.2} tok/s ({:.2} ms/tok across {} tokens)",
        (tokens as f64) / secs,
        (secs * 1e3) / (tokens as f64),
        tokens
    );
}

fn bench_transformers(
    pool: &RowThreadPool,
    #[cfg(target_os = "macos")] metal_ctx: Option<&MetalContext>,
    quick: bool,
) {
    println!("\n--- Part C: End-to-End Resident Transformer Decode (tok/s & GB/s) ---");
    println!(
        " {:<15} {:>7} {:>8} | {:>9} {:>8} {:>7} | {:>9} {:>8} {:>7}",
        "Model", "Weights", "Wt MB", "CPU ms/t", "CPU tok/s", "GB/s", "Metal ms/t", "MTL tok/s", "GB/s"
    );
    println!(" {}", "-".repeat(98));

    let specs = [
        (
            "eightb-8L",
            ModelConfig {
                n_layers: 8,
                dim: 512,
                hidden_dim: 1024,
                n_heads: 8,
                n_kv_heads: 8,
                head_dim: 64,
                vocab_size: 256,
                max_seq: 512,
                rope_theta: 10000.0,
                rms_eps: 1e-5,
                rope_neox: false,
            },
            if quick { 64usize } else { 256usize },
            32usize,
        ),
        (
            "1.5B-ternary",
            ModelConfig {
                n_layers: 24,
                dim: 2048,
                hidden_dim: 5632,
                n_heads: 16,
                n_kv_heads: 8,
                head_dim: 128,
                vocab_size: 32000,
                max_seq: 512,
                rope_theta: 10000.0,
                rms_eps: 1e-5,
                rope_neox: false,
            },
            if quick { 16 } else { 48 },
            8,
        ),
        (
            "3B-active-MoE",
            ModelConfig {
                n_layers: 28,
                dim: 2560,
                hidden_dim: 6784,
                n_heads: 20,
                n_kv_heads: 4,
                head_dim: 128,
                vocab_size: 32000,
                max_seq: 512,
                rope_theta: 10000.0,
                rms_eps: 1e-5,
                rope_neox: false,
            },
            if quick { 12 } else { 32 },
            6,
        ),
        (
            "7B-ternary",
            ModelConfig {
                n_layers: 32,
                dim: 4096,
                hidden_dim: 11008,
                n_heads: 32,
                n_kv_heads: 8,
                head_dim: 128,
                vocab_size: 32000,
                max_seq: 512,
                rope_theta: 10000.0,
                rms_eps: 1e-5,
                rope_neox: false,
            },
            if quick { 8 } else { 24 },
            4,
        ),
    ];

    for (name, cfg, measure_toks, warmup_toks) in specs {
        let model = KolibryModel::synthetic(name, cfg, 0xA5A5_0001 + cfg.dim as u64);
        let wt_b = (model.total_ternary_weights() as f64) / 1e9;
        let wt_bytes = model.total_packed_bytes() as f64;
        let wt_mb = wt_bytes / (1024.0 * 1024.0);

        // Metal GPU ALU 2-row 1-CB (run first on cool chip)
        #[cfg(target_os = "macos")]
        let (mtl_ms_s, mtl_ts_s, mtl_gbs_s) = if let Some(ctx) = metal_ctx {
            let (mcfg, mlayers) = model.as_metal_config_and_layers();
            let mut mmodel = MetalResidentModel::new(
                ctx,
                mcfg,
                &model.token_emb,
                &model.lm_head.packed,
                model.lm_head.scale,
                &model.norm_out,
                &mlayers,
            )
            .expect("Metal resident model create");

            let mut mtok = 1u32;
            for p in 0..warmup_toks {
                mtok = mmodel
                    .forward_next_token(mtok % mcfg.vocab_size, p as u32)
                    .unwrap();
            }
            let gpu_t0 = Instant::now();
            for i in 0..measure_toks {
                mtok = mmodel
                    .forward_next_token(
                        mtok % mcfg.vocab_size,
                        ((warmup_toks + i) % cfg.max_seq) as u32,
                    )
                    .unwrap();
            }
            std::hint::black_box(mtok);
            let gpu_s = gpu_t0.elapsed().as_secs_f64();
            let ms_tok = (gpu_s * 1e3) / (measure_toks as f64);
            let tok_s = (measure_toks as f64) / gpu_s;
            let gbs = (wt_bytes * (measure_toks as f64)) / (gpu_s * 1e9);
            (
                format!("{ms_tok:>8.2}ms"),
                format!("{tok_s:>8.2}"),
                format!("{gbs:>7.1}"),
            )
        } else {
            ("     n/a".into(), "     n/a".into(), "    n/a".into())
        };

        #[cfg(not(target_os = "macos"))]
        let (mtl_ms_s, mtl_ts_s, mtl_gbs_s) =
            ("     n/a".to_string(), "     n/a".to_string(), "    n/a".to_string());

        // CPU ASM 4-row sdot
        let mut sc = CpuScratch::new(&model.cfg);
        let mut tok = 1usize;
        for p in 0..warmup_toks {
            tok = forward_cpu_token(&model, pool, &mut sc, tok % cfg.vocab_size, p);
        }
        let cpu_t0 = Instant::now();
        for i in 0..measure_toks {
            tok = forward_cpu_token(
                &model,
                pool,
                &mut sc,
                tok % cfg.vocab_size,
                (warmup_toks + i) % cfg.max_seq,
            );
        }
        std::hint::black_box(tok);
        let cpu_s = cpu_t0.elapsed().as_secs_f64();
        let cpu_ms_tok = (cpu_s * 1e3) / (measure_toks as f64);
        let cpu_tok_s = (measure_toks as f64) / cpu_s;
        let cpu_gbs = (wt_bytes * (measure_toks as f64)) / (cpu_s * 1e9);

        println!(
            " {:<15} {:>6.2}B {:>6.1}MB | {:>7.2}ms {:>8.2} {:>7.1} | {:>9} {:>8} {:>7}",
            name, wt_b, wt_mb, cpu_ms_tok, cpu_tok_s, cpu_gbs, mtl_ms_s, mtl_ts_s, mtl_gbs_s
        );
    }

    // Keep unused helper reference live if needed for verify
    let _ = (int2_g32_dot, pack_mlx_ternary_row, ospop_pack5_row, Trit::Pos);
}

fn fill_synthetic_pack5(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let stride = cols.div_ceil(5);
    let mut out = vec![0u8; rows * stride];
    let mut s = splitmix64(seed ^ ((rows as u64) << 24) ^ (cols as u64));
    for slot in &mut out {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        *slot = ((s ^ (s >> 30)) % 243) as u8;
    }
    out
}

fn bench_ospop_pack5_and_steering(
    pool: &RowThreadPool,
    #[cfg(target_os = "macos")] metal_ctx: Option<&MetalContext>,
    quick: bool,
) {
    println!("\n--- Part D: ospop 1.6-bpw pack5 GEMV, Diff Patching & L22 Steering ---");
    let rows = 32000usize;
    let cols = 4096usize;
    let p5_stride = cols.div_ceil(5);
    let w_base = fill_synthetic_pack5(rows, cols, 0x158B_0001);
    let w_delta = fill_synthetic_pack5(rows, cols, 0x158B_0002);
    let p5_mb = (w_base.len() as f64) / (1024.0 * 1024.0);

    let mut x_i8 = vec![0i8; cols];
    #[cfg(target_os = "macos")]
    let mut x_h16 = vec![0u16; cols];
    for c in 0..cols {
        let v = ((splitmix64(c as u64 ^ 0xA11C) % 13) as i8) - 6;
        x_i8[c] = v;
        #[cfg(target_os = "macos")]
        {
            x_h16[c] = f32_to_f16_bits(v as f32);
        }
    }

    let mut y_scalar = vec![0i32; rows];
    let mut y_asm1 = vec![0i32; rows];
    let mut y_asm_n = vec![0i32; rows];

    ospop_pack5_gemv_scalar(&w_base, &x_i8, &mut y_scalar, rows, cols);
    pack5_ternary_gemv(&w_base, &x_i8, &mut y_asm1, rows, cols);
    assert_eq!(y_scalar, y_asm1, "pack5 ASM-1T parity failed");

    let run_mt_p5 = |y_out: &mut [i32]| {
        let ptr = y_out.as_mut_ptr() as usize;
        pool.parallel_rows(rows, &|r0, r1| {
            let slice =
                unsafe { core::slice::from_raw_parts_mut((ptr as *mut i32).add(r0), r1 - r0) };
            pack5_ternary_gemv(
                &w_base[r0 * p5_stride..r1 * p5_stride],
                &x_i8,
                slice,
                r1 - r0,
                cols,
            );
        });
    };
    run_mt_p5(&mut y_asm_n);
    assert_eq!(y_scalar, y_asm_n, "pack5 ASM-NT parity failed");

    let t0 = Instant::now();
    ospop_pack5_gemv_scalar(&w_base, &x_i8, &mut y_scalar, rows, cols);
    std::hint::black_box(&y_scalar);
    let sc_us = t0.elapsed().as_secs_f64() * 1e6;

    let cpu_iters = if quick { 4u32 } else { 8u32 };
    let t1 = Instant::now();
    for _ in 0..cpu_iters {
        pack5_ternary_gemv(&w_base, &x_i8, &mut y_asm1, rows, cols);
        std::hint::black_box(&y_asm1);
    }
    let a1_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(cpu_iters);

    let t2 = Instant::now();
    for _ in 0..cpu_iters {
        run_mt_p5(&mut y_asm_n);
        std::hint::black_box(&y_asm_n);
    }
    let an_us = t2.elapsed().as_secs_f64() * 1e6 / f64::from(cpu_iters);

    println!(
        " 32000x4096 pack5 ({:.2} MB vs 31.25 MB pack4): Scalar {:.1}us ({:.1} GB/s) | ASM-1T {:.1}us ({:.1} GB/s) | ASM-NT {:.1}us ({:.1} GB/s)",
        p5_mb,
        sc_us,
        (w_base.len() as f64) / (sc_us * 1e3),
        a1_us,
        (w_base.len() as f64) / (a1_us * 1e3),
        an_us,
        (w_base.len() as f64) / (an_us * 1e3),
    );

    #[cfg(target_os = "macos")]
    if let Some(ctx) = metal_ctx {
        let mut scratch = ctx
            .create_gemv_scratch(w_base.len(), cols * 2, rows * 4)
            .unwrap();
        scratch.upload_weights(&w_base).unwrap();
        scratch.upload_x_f16(&x_h16).unwrap();
        let mut gpu_y = vec![0.0f32; rows];
        scratch
            .gemv_pack5_f32(ctx, rows, cols, 0.25, 1, Some(&mut gpu_y))
            .unwrap();
        for (r, &gv) in gpu_y.iter().enumerate() {
            let exp = (y_scalar[r] as f32) * 0.25;
            assert!((gv - exp).abs() < 0.05, "pack5 Metal mismatch row {r}: {gv} vs {exp}");
        }

        let batch = if quick { 10u32 } else { 20u32 };
        scratch.gemv_pack5_f32(ctx, rows, cols, 0.25, 2, None).unwrap();
        let tp = Instant::now();
        scratch
            .gemv_pack5_f32(ctx, rows, cols, 0.25, batch, None)
            .unwrap();
        let p5_us = tp.elapsed().as_secs_f64() * 1e6 / f64::from(batch);
        let p5_gbs = (w_base.len() as f64) / (p5_us * 1e3);

        let overlay = Pack5DiffOverlay {
            base_pack5: &w_base,
            base_scale: 0.25,
            delta_pack5: &w_delta,
            delta_scale: 0.005,
            rows,
            cols,
        };
        let mut diff_out = vec![0.0f32; rows];
        ctx.gemv_pack5_diff_overlay_f32(overlay, &x_h16, Some(&mut diff_out), 1)
            .unwrap();
        let td = Instant::now();
        ctx.gemv_pack5_diff_overlay_f32(overlay, &x_h16, None, batch)
            .unwrap();
        let diff_us = td.elapsed().as_secs_f64() * 1e6 / f64::from(batch);
        let diff_gbs = ((w_base.len() + w_delta.len()) as f64) / (diff_us * 1e3);

        println!(
            " Metal pack5 ALU  : {:.1}us ({:.1} GB/s) | 1-CB Diff Overlay (Base+dW): {:.1}us ({:.1} GB/s)",
            p5_us, p5_gbs, diff_us, diff_gbs
        );

        // End-to-end 1.5B-ternary L22 Contrastive Activation Steering (alpha = 2.0)
        let cfg = ModelConfig {
            n_layers: 24,
            dim: 2048,
            hidden_dim: 5632,
            n_heads: 16,
            n_kv_heads: 8,
            head_dim: 128,
            vocab_size: 32000,
            max_seq: 512,
            rope_theta: 10000.0,
            rms_eps: 1e-5,
            rope_neox: false,
        };
        let model = KolibryModel::synthetic("1.5B-steered", cfg, 0x2222_0001);
        let steer_vec = vec![0.02f32; cfg.dim];
        let measure_toks = if quick { 16usize } else { 32usize };
        let wt_bytes = model.total_packed_bytes() as f64;

        let (mcfg, base_layers) = model.as_metal_config_and_layers();
        let mut m_base = MetalResidentModel::new(
            ctx,
            mcfg,
            &model.token_emb,
            &model.lm_head.packed,
            model.lm_head.scale,
            &model.norm_out,
            &base_layers,
        )
        .unwrap();
        let mut tok = 1u32;
        for p in 0..4usize {
            tok = m_base.forward_next_token(tok, p as u32).unwrap();
        }
        let tb = Instant::now();
        for i in 0..measure_toks {
            tok = m_base.forward_next_token(tok, (4 + i) as u32).unwrap();
        }
        let base_s = tb.elapsed().as_secs_f64();
        drop(m_base);

        let (_, steered_layers) =
            model.as_metal_config_and_layers_steered(Some(22), &steer_vec, 2.0);
        let mut m_steer = MetalResidentModel::new(
            ctx,
            mcfg,
            &model.token_emb,
            &model.lm_head.packed,
            model.lm_head.scale,
            &model.norm_out,
            &steered_layers,
        )
        .unwrap();
        let mut stok = 1u32;
        for p in 0..4usize {
            stok = m_steer.forward_next_token(stok, p as u32).unwrap();
        }
        let ts = Instant::now();
        for i in 0..measure_toks {
            stok = m_steer.forward_next_token(stok, (4 + i) as u32).unwrap();
        }
        let steer_s = ts.elapsed().as_secs_f64();

        println!(
            " 1.5B-ternary L22 : Base {:.2}ms ({:.2} tok/s, {:.1} GB/s) | L22 Steered (a=2.0): {:.2}ms ({:.2} tok/s, {:.1} GB/s)",
            (base_s * 1e3) / (measure_toks as f64),
            (measure_toks as f64) / base_s,
            (wt_bytes * (measure_toks as f64)) / (base_s * 1e9),
            (steer_s * 1e3) / (measure_toks as f64),
            (measure_toks as f64) / steer_s,
            (wt_bytes * (measure_toks as f64)) / (steer_s * 1e9),
        );
    }
}
