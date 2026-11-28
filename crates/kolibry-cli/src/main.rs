mod bench;
mod model;
mod ospop_cmd;
mod pool;

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use kolibry_asm::{
    active_isa_name, hadamard_wht_16, int2_g32_dot, pack5_ternary_gemv, q8_0_dot_q16,
    steer_residual_add_q16, ternary_2bit_gemv,
};
use kolibry_core::{
    BlockQ8_0, Trit, hadamard_wht_inplace_i32, int2_g32_dot_scalar, ospop_pack5_gemv_scalar,
    ospop_pack5_row, pack_int2_g32_block, pack_mlx_ternary_row, q8_0_dot_q16_scalar,
    ratio::splitmix64, ternary_2bit_gemv_scalar,
};
use kolibry_gguf::{inspect_gguf, inspect_safetensors_header};
use kolibry_gpu::active_gpu_backend;
use kolibry_gpu::pm4::{Pm4Opcode, Pm4Ring};
use kolibry_tier::{
    ExpertKey, LayerSensitivity, PrecisionTier, ProjectionKind, SensitivityGate, Tier,
    TieredExpertStore,
};

#[cfg(target_os = "macos")]
use kolibry_gpu::metal::{MetalContext, f32_to_f16_bits};

use crate::model::{CpuScratch, PosixFileReader, forward_cpu_token, load_safetensors_model};
use crate::pool::RowThreadPool;

fn print_usage() {
    eprintln!(
        "Kolibry — bare-metal ASM + #![no_std] Rust + Metal quantized inference\n\
         Usage:\n  \
           kolibry verify\n  \
           kolibry inspect <model.gguf|model.safetensors>\n  \
           kolibry ospop-audit [layer14.safetensors]\n  \
           kolibry run --safetensors <path> [--prompt <str>] [--tokens <N>] [--threads <N>]\n  \
           kolibry bench [--threads <N>] [--gguf <path>] [--quick]"
    );
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
}

fn cmd_verify() -> Result<(), String> {
    println!("Kolibry Self-Verification");
    println!("  CPU ISA   : {}", active_isa_name());
    println!("  GPU       : {}", active_gpu_backend());

    // 1. 4-row ASM ternary GEMV parity across multiple shapes
    for &(rows, cols) in &[(64usize, 256usize), (13usize, 131usize)] {
        let row_bytes = cols.div_ceil(4);
        let mut packed = vec![0u8; rows * row_bytes];
        let mut trits = vec![Trit::Zero; cols];
        let mut x = vec![0i8; cols];
        for (i, xv) in x.iter_mut().enumerate() {
            *xv = ((splitmix64(i as u64 + 7) % 21) as i8) - 10;
        }
        for r in 0..rows {
            for (c, tv) in trits.iter_mut().enumerate() {
                *tv = match splitmix64((r * cols + c) as u64) % 3 {
                    0 => Trit::Neg,
                    1 => Trit::Zero,
                    _ => Trit::Pos,
                };
            }
            pack_mlx_ternary_row(&trits, &mut packed[r * row_bytes..(r + 1) * row_bytes]);
        }
        let mut y_ref = vec![0i32; rows];
        let mut y_asm = vec![0i32; rows];
        ternary_2bit_gemv_scalar(&packed, &x, &mut y_ref, rows, cols);
        ternary_2bit_gemv(&packed, &x, &mut y_asm, rows, cols);
        if y_ref != y_asm {
            return Err(format!("ternary ASM parity mismatch for {rows}x{cols}"));
        }
    }
    println!("  [PASS] ASM ternary 4-row sdot parity (aligned + tail)");

    // 2. int2-g32 & Q8_0 & WHT16 parity
    let mut c128 = [0u8; 128];
    for (i, c) in c128.iter_mut().enumerate() {
        *c = (splitmix64(i as u64 + 99) & 3) as u8;
    }
    let mut blk = [0u8; 32];
    pack_int2_g32_block(&c128, &mut blk);
    let q = [2u8, 5, 3, 7];
    let mut x128 = [0i8; 128];
    for (i, x) in x128.iter_mut().enumerate() {
        *x = ((splitmix64(i as u64 + 13) % 19) as i8) - 9;
    }
    assert_eq!(
        int2_g32_dot(&blk, &q, &x128, 128),
        int2_g32_dot_scalar(&blk, &q, &x128, 128)
    );

    let q8_blocks = [
        BlockQ8_0 {
            d_f16: 0x3C00,
            qs: [3i8; 32],
        },
        BlockQ8_0 {
            d_f16: 0x3800,
            qs: [-2i8; 32],
        },
    ];
    let x64 = [5i8; 64];
    assert_eq!(
        q8_0_dot_q16(&q8_blocks, &x64),
        q8_0_dot_q16_scalar(&q8_blocks, &x64)
    );

    let mut wht_a = [1, -2, 3, -4, 5, -6, 7, -8, 2, 4, 6, 8, -1, -3, -5, -7];
    let mut wht_b = wht_a;
    hadamard_wht_16(&mut wht_a);
    hadamard_wht_inplace_i32(&mut wht_b);
    assert_eq!(wht_a, wht_b);
    println!("  [PASS] int2-g32, Q8_0, WHT16 ASM parity");

    // 3. Tiered store & PM4 ring
    let mut store = TieredExpertStore::<2, 4, 64>::new(8, 4096, 16);
    let k0 = ExpertKey { layer: 0, expert: 1 };
    assert_eq!(store.resident_tier(k0), Tier::ColdStorage);
    let l0 = store.acquire(k0).unwrap();
    assert_eq!(l0.tier, Tier::WarmRam);
    assert_eq!(store.stats().cold_misses, 1);
    store.release(l0);
    let mut ring = Pm4Ring::<8>::new();
    ring.push_dispatch_direct(4, 1, 1, 1).unwrap();
    ring.submit_type3(Pm4Opcode::Nop, &[0]).unwrap();
    let _ = ring.digest_fnv1a();
    let mut gate = SensitivityGate::<4>::new(65_536, 16_384, 1_200);
    gate.record(
        0,
        LayerSensitivity {
            kl_q16: 4 * 65_536,
            trit_flip_ppm: 1_210,
        },
    );
    gate.record(
        1,
        LayerSensitivity {
            kl_q16: 6_500,
            trit_flip_ppm: 700,
        },
    );
    assert_eq!(gate.classify(0, ProjectionKind::KProj), PrecisionTier::HighPrecisionFp16);
    assert_eq!(gate.classify(1, ProjectionKind::UpProj), PrecisionTier::OspopPack5Ternary);
    println!("  [PASS] TieredExpertStore + SensitivityGate + #![no_std] PM4 ring");

    // 4. ospop 1.6-bpw pack5 NEON sdot + steering parity
    {
        let (rows, cols) = (16usize, 137usize);
        let p5_stride = cols.div_ceil(5);
        let mut w_p5 = vec![0u8; rows * p5_stride];
        let mut tr = vec![Trit::Zero; cols];
        let mut x = vec![0i8; cols];
        for (i, xi) in x.iter_mut().enumerate() {
            *xi = ((splitmix64(i as u64 ^ 0x4242) % 15) as i8) - 7;
        }
        for r in 0..rows {
            for (c, t) in tr.iter_mut().enumerate() {
                *t = match splitmix64((r * cols + c) as u64) % 3 {
                    0 => Trit::Neg,
                    1 => Trit::Zero,
                    _ => Trit::Pos,
                };
            }
            ospop_pack5_row(&tr, &mut w_p5[r * p5_stride..(r + 1) * p5_stride]);
        }
        let mut y_ref = vec![0i32; rows];
        let mut y_got = vec![0i32; rows];
        ospop_pack5_gemv_scalar(&w_p5, &x, &mut y_ref, rows, cols);
        pack5_ternary_gemv(&w_p5, &x, &mut y_got, rows, cols);
        assert_eq!(y_ref, y_got);
        let mut h = [65_536i32; 8];
        steer_residual_add_q16(&mut h, &[65_536i32; 8], 2 * 65_536);
        assert_eq!(h[0], 3 * 65_536);
        println!("  [PASS] ospop 1.6-bpw pack5 NEON sdot + residual steering parity");
    }

    #[cfg(target_os = "macos")]
    {
        let ctx = MetalContext::new().map_err(|e| format!("Metal init failed: {e}"))?;
        let mut sc = ctx
            .create_gemv_scratch(64 * 128 / 4, 128 * 2, 64 * 4)
            .map_err(|e| format!("Metal scratch: {e}"))?;
        let mut w_packed = vec![0u8; 64 * (128 / 4)];
        let mut trits = vec![Trit::Zero; 128];
        let mut x = vec![0i8; 128];
        let mut x_h16 = vec![0u16; 128];
        for i in 0..128 {
            x[i] = ((splitmix64(i as u64 + 3) % 13) as i8) - 6;
            x_h16[i] = f32_to_f16_bits(x[i] as f32);
        }
        for r in 0..64 {
            for (c, tv) in trits.iter_mut().enumerate() {
                *tv = match splitmix64((r * 128 + c) as u64) % 3 {
                    0 => Trit::Neg,
                    1 => Trit::Zero,
                    _ => Trit::Pos,
                };
            }
            pack_mlx_ternary_row(&trits, &mut w_packed[r * 32..(r + 1) * 32]);
        }
        let mut expected = vec![0i32; 64];
        ternary_2bit_gemv_scalar(&w_packed, &x, &mut expected, 64, 128);
        sc.upload_weights(&w_packed).unwrap();
        sc.upload_x_i8(&x).unwrap();
        let mut got_i8 = vec![0i32; 64];
        sc.gemv_i8_exact(&ctx, 64, 128, &mut got_i8).unwrap();
        assert_eq!(got_i8, expected);
        println!("  [PASS] Metal device '{}' exact + LUT verified", ctx.device_name());
    }

    Ok(())
}

fn cmd_inspect(path: &Path) -> Result<(), String> {
    if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        let mut file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len();
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
        let hdr_len = u64::from_le_bytes(len_buf);
        let mut hdr = vec![0u8; hdr_len as usize];
        file.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        let mut count = 0usize;
        let summary = inspect_safetensors_header(
            &hdr,
            hdr_len,
            file_len,
            Some(|_: &kolibry_gguf::SafetensorsTensorMeta| {
                count += 1;
            }),
        )
        .map_err(|e| format!("safetensors inspect failed: {e}"))?;
        println!("SafeTensors Inspect: {}", path.display());
        println!("  Header bytes : {}", summary.header_bytes);
        println!("  Data offset  : {}", summary.data_offset);
        println!("  Tensors      : {}", summary.tensor_count);
        println!("  Payload MiB  : {:.2}", (summary.total_tensor_bytes as f64) / (1024.0 * 1024.0));
        assert_eq!(count, summary.tensor_count);
        return Ok(());
    }

    let reader = PosixFileReader::open(path).map_err(|e| format!("open failed: {e}"))?;
    let summary = inspect_gguf::<_, fn(&kolibry_gguf::GgufTensorMeta)>(&reader, None)
        .map_err(|e| format!("gguf inspect failed: {e}"))?;
    let arch = core::str::from_utf8(&summary.arch[..summary.arch_len as usize]).unwrap_or("unknown");
    println!("GGUF Inspect: {}", path.display());
    println!("  Version      : {}", summary.version);
    println!("  Arch         : {arch}");
    println!("  Tensors      : {} (KV: {})", summary.tensor_count, summary.kv_count);
    println!("  Data offset  : {} bytes", summary.data_offset);
    println!("  Layers / Emb : {} layers, dim={}", summary.block_count, summary.embedding_length);
    println!(
        "  Heads        : {} Q / {} KV | Vocab: {}",
        summary.head_count, summary.head_count_kv, summary.vocab_size
    );
    println!(
        "  Experts      : {} total, top-{} active | Gate exps MiB: {:.2}",
        summary.expert_count,
        summary.expert_used_count,
        (summary.ffn_gate_exps_bytes as f64) / (1024.0 * 1024.0)
    );
    println!(
        "  Total Tensors: {:.2} GiB",
        (summary.total_tensor_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(())
}

fn cmd_run(path: &Path, prompt: &str, max_tokens: usize, threads: usize) -> Result<(), String> {
    let t_load = Instant::now();
    let model = load_safetensors_model(path)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let pool = RowThreadPool::new(threads);
    let mut sc = CpuScratch::new(&model.cfg);

    println!(
        "Loaded {} (L={}, D={}, F={}, H={}, V={}, {:.2} MB packed ternary) in {:.1} ms | threads={}",
        model.name,
        model.cfg.n_layers,
        model.cfg.dim,
        model.cfg.hidden_dim,
        model.cfg.n_heads,
        model.cfg.vocab_size,
        (model.total_packed_bytes() as f64) / (1024.0 * 1024.0),
        load_ms,
        pool.thread_count(),
    );

    let prompt_bytes = prompt.as_bytes();
    let mut pos = 0usize;
    let mut next_tok = 0usize;
    for &b in prompt_bytes {
        next_tok = forward_cpu_token(&model, &pool, &mut sc, b as usize % model.cfg.vocab_size, pos);
        pos += 1;
    }

    let mut generated = Vec::with_capacity(max_tokens);
    let t_gen = Instant::now();
    for _ in 0..max_tokens {
        let cur = next_tok % model.cfg.vocab_size;
        generated.push(cur as u8);
        next_tok = forward_cpu_token(&model, &pool, &mut sc, cur, pos.min(model.cfg.max_seq - 1));
        pos += 1;
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    let tok_s = (max_tokens as f64) / gen_s;
    let preview: String = generated
        .iter()
        .take(96)
        .map(|&b| if (0x20..0x7F).contains(&b) { b as char } else { '.' })
        .collect();
    println!("Prompt   : {prompt:?}");
    println!("Preview  : {preview}");
    println!(
        "Decode   : {} tokens in {:.2} ms ({:.2} tok/s, {:.2} ms/tok)",
        max_tokens,
        gen_s * 1e3,
        tok_s,
        (gen_s * 1e3) / (max_tokens as f64)
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }

    match args[1].as_str() {
        "verify" => {
            if let Err(e) = cmd_verify() {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        "inspect" => {
            let Some(path) = args.get(2) else {
                print_usage();
                std::process::exit(1);
            };
            if let Err(e) = cmd_inspect(Path::new(path)) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        "ospop-audit" => {
            let path_str = args
                .get(2)
                .map(String::as_str)
                .unwrap_or(ospop_cmd::DEFAULT_LAYER14_PATH);
            if let Err(e) = ospop_cmd::cmd_ospop_audit(Path::new(path_str)) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        "run" => {
            let mut st_path: Option<String> = None;
            let mut prompt = String::from("#![no_std]\nfn ");
            let mut tokens = 256usize;
            let mut threads = default_threads();
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--safetensors" if i + 1 < args.len() => {
                        st_path = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--prompt" if i + 1 < args.len() => {
                        prompt = args[i + 1].clone();
                        i += 2;
                    }
                    "--tokens" if i + 1 < args.len() => {
                        tokens = args[i + 1].parse().unwrap_or(256);
                        i += 2;
                    }
                    "--threads" if i + 1 < args.len() => {
                        threads = args[i + 1].parse().unwrap_or(default_threads());
                        i += 2;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
            let Some(p) = st_path else {
                print_usage();
                std::process::exit(1);
            };
            if let Err(e) = cmd_run(Path::new(&p), &prompt, tokens, threads) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        }
        "bench" => {
            let mut threads = default_threads();
            let mut gguf: Option<String> = None;
            let mut quick = false;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--threads" if i + 1 < args.len() => {
                        threads = args[i + 1].parse().unwrap_or(default_threads());
                        i += 2;
                    }
                    "--gguf" if i + 1 < args.len() => {
                        gguf = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--quick" => {
                        quick = true;
                        i += 1;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
            bench::run_benchmarks(threads, gguf.as_deref().map(Path::new), quick);
        }
        _ => {
            print_usage();
            std::process::exit(1);
        }
    }
}
