# Kolibry

Pure bare-metal assembly + `#![no_std]` Rust 2024 + native Metal/CUDA/PM4 inference engine — zero `crates.io` dependencies anywhere in the workspace.

Kolibry rewrites the tiered MoE + low-bit inference architecture cleanly from first principles in `#![no_std]` Rust (`resolver = "3"`) paired with register-resident AArch64 NEON `sdot`, `x86_64` AVX2 / AVX-512BW+VNNI, branchless Apple Metal 2-row ALU kernels inside a single `MTLCommandBuffer`, NVIDIA CUDA `sm_89`, and 64-byte aligned AMD CDNA3 Type-3 PM4 rings.

## Workspace Crates

| Crate | `no_std` | Purpose |
| :--- | :--- | :--- |
| [`kolibry-core`](crates/kolibry-core/src/lib.rs) | `#![cfg_attr(not(test), no_std)]` | Exact `Ratio` Q15.16 integer arithmetic (zero floats), `EpochBumpArena`, 2-bit ternary AbsMean packing/GEMV, BITCOS sparse ternary, Colibri Lloyd-Max `int2-g32` (`{-10,-3,+3,+10}`), GGML `Q8_0`/`Q4_K`, WHT-16, `EngramHasher`, 4x4 Sinkhorn |
| [`kolibry-asm`](crates/kolibry-asm/src/lib.rs) | `#![cfg_attr(not(test), no_std)]` | Bare-metal inline `asm!` kernels: AArch64 4-row tiled NEON `sdot` with once-per-row `addv`, NEON `tbl`+`sdot` `int2-g32`, `Q8_0` `sdot`, WHT-16, baseline NEON fallback (`aarch64-unknown-none`), `x86_64` AVX2 `pshufb` & AVX-512 `vpdpbusd` |
| [`kolibry-tier`](crates/kolibry-tier/src/lib.rs) | `#![cfg_attr(not(test), no_std)]` | Zero-alloc `HotGpu` / `WarmRam` / `ColdStorage` LRU + demand-frequency MoE expert store with active lease pinning, Markov next-layer predictor, and Q15.16 top-K router |
| [`kolibry-gguf`](crates/kolibry-gguf/src/lib.rs) | `#![cfg_attr(not(test), no_std)]` | Bounds-checked GGUF v2/v3 parser via `ReadAt` trait (supports slice, UEFI block I/O, or POSIX `pread`) and SafeTensors JSON header inspector |
| [`kolibry-gpu`](crates/kolibry-gpu/src/lib.rs) | `#![cfg_attr(not(feature = "std"), no_std)]` | `#![no_std]` AMD CDNA3 Type-3 PM4 ring (`pm4.rs`), NVIDIA CUDA `sm_89` kernels (`kolibry_cuda.cu`), and Apple Metal 2-row branchless ALU + single-`MTLCommandBuffer` resident decoder (`kolibry_metal.metal` / `kolibry_metal_bridge.m`) |
| [`kolibry-cli`](crates/kolibry-cli/src/main.rs) | `std` (0 external deps) | Zero-dependency runner and benchmark binary (`verify`, `inspect`, `run`, `bench`) using a hybrid spin+`Condvar` worker pool and `pread` GGUF/SafeTensors loaders |

## Apple M1 Max Observed Performance

Measured on Apple M1 Max (64 GB unified memory, macOS 27.2, `rustc 1.100.1`, `release` build) via `kolibry run` and `kolibry bench`:

### Real SafeTensors Model (`eightb-nostd-rust-coder-ternary-engram-v1/model.safetensors`, L=8, D=512, F=1024, 4.03 MB packed)
- **Kolibry CPU (`aarch64-neon-4row-sdot`)**: **`306.29 tok/s`** (`3.26 ms/tok`, 256 tokens in `835.80 ms`)

### Part A: Isolated 2-Bit Ternary GEMV (`kolibry bench`)

| Shape | Weight MB | Scalar (`GB/s`) | ASM 1T (`GB/s`) | ASM 8T (`GB/s`) | Metal ALU 2-row (`GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `2048x2048` | `1.00 MB` | `1255.7 us` (`0.8`) | `161.8 us` (`6.5`) | `254.6 us` (`4.1`) | **`43.8 us` (`23.9`)** |
| `6144x2048` | `3.00 MB` | `2891.4 us` (`1.1`) | `587.7 us` (`5.4`) | `485.5 us` (`6.5`) | **`66.4 us` (`47.4`)** |
| `11008x4096` | `10.75 MB` | `12668.8 us` (`0.9`) | `4222.8 us` (`2.7`) | `1276.4 us` (`8.8`) | **`87.3 us` (`129.2`)** |
| `32000x4096` | `31.25 MB` | `71934.8 us` (`0.5`) | `15575.1 us` (`2.1`) | **`2813.2 us` (`11.6`)** | **`338.9 us` (`96.7`)** |

*Previous `colibri` M1 Max `32000x4096` baselines: C `matmul_i2` `20089.4 us` (`1.6 GB/s`), C-hosted NEON `sdot` `6150.1 us` (`5.3 GB/s`), Metal `497.5 us` (`65.9 GB/s`).*

### Part B: Real 3-Tier Expert Caching + POSIX `pread` Streaming (`qwen3.6-35b-a3b-coding-mtp-q4_K_M.gguf`)
- File: `20.22 GiB`, `41` layers, `256` experts/layer, top-`8` active, `576.0 KiB`/expert
- `96` tokens (`31,488` expert requests): `28,864` Hot + `1,312` Warm + `1,312` Cold `pread` misses (`738.0 MiB` streamed)
- Hit rate: **`95.83%`** at **`141.72 tok/s`** (`7.06 ms/tok`)

### Part C: End-to-End Resident Transformer Decode (Metal 1-CommandBuffer vs Prior `colibri` Metal 1-CB)

| Model | Active Weights | Wt MB | Kolibry CPU (`tok/s`) | Prior `colibri` Metal 1-CB (`tok/s`) | Kolibry Metal (`kolibry bench`) | Kolibry Metal (`--quick`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eightb-8L` | `0.02B` | `5.0 MB` | `144.05` (`0.8 GB/s`) | `263.26` | `149.26` (`0.8 GB/s`) | **`332.94`** (`1.8 GB/s`) |
| `1.5B-ternary` | `1.20B` | `285.6 MB` | `2.54` | `64.91` (`18.6 GB/s`) | **`122.14`** (`36.6 GB/s`) | `118.03` (`35.3 GB/s`) |
| `3B-active-MoE` | `1.98B` | `472.3 MB` | `3.44` | `43.31` (`21.6 GB/s`) | `68.87` (`34.1 GB/s`) | **`87.29`** (`43.2 GB/s`) |
| `7B-ternary` | `5.80B` | `1383.2 MB` | `2.20` (`3.2 GB/s`) | `35.00` (`50.8 GB/s`) | **`48.54`** (`70.4 GB/s`) | **`51.26`** (`74.4 GB/s`) |

## Build, Verify, & Run

```bash
# Unit tests and strict Clippy
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Bare-metal #![no_std] verification
RUSTFLAGS="" cargo check --target aarch64-unknown-none \
  -p kolibry-core -p kolibry-asm -p kolibry-tier -p kolibry-gguf -p kolibry-gpu \
  --no-default-features

# x86_64 SIMD verification (baseline, AVX2, AVX-512BW+VNNI)
RUSTFLAGS="" cargo check --target x86_64-apple-darwin -p kolibry-core -p kolibry-asm -p kolibry-tier -p kolibry-gguf
RUSTFLAGS="-C target-feature=+avx2" cargo check --target x86_64-apple-darwin -p kolibry-asm
RUSTFLAGS="-C target-feature=+avx512f,+avx512bw,+avx512vnni" cargo check --target x86_64-apple-darwin -p kolibry-asm

# Release build & CLI
cargo build --release -p kolibry-cli
cargo run --release -p kolibry-cli -- verify
cargo run --release -p kolibry-cli -- inspect /path/to/model.gguf
cargo run --release -p kolibry-cli -- run --safetensors /path/to/model.safetensors --tokens 256
cargo run --release -p kolibry-cli -- bench
```

## License

Apache-2.0
