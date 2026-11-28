# Kolibry `v0.2.2`

Pure bare-metal assembly + `#![no_std]` Rust 2024 + native Metal/CUDA/PM4 inference & weight-programming engine, zero `crates.io` dependencies anywhere in the workspace.

Kolibry combines bare-metal AArch64 NEON `sdot`, `x86_64` AVX2 / AVX-512BW+VNNI, branchless Apple Metal 2-row ALU kernels inside a single `MTLCommandBuffer`, NVIDIA CUDA `sm_89`, and 64-byte aligned AMD CDNA3 Type-3 PM4 rings with exact `#![no_std]` **OmnispherePop (`8b-is/omnispherepop`)** 1.6-bpw (`pack5`) weight programming, GRPO diff overlays, RLVR sensitivity gating, orthogonal integer Hadamard pre-rotation, and single-CB L22 contrastive activation steering.

## Workspace Crates

| Crate | `no_std` | Purpose |
| :--- | :--- | :--- |
| [`kolibry-core`](crates/kolibry-core/src/lib.rs) | `#![cfg_attr(not(test), no_std)]` | Exact `Ratio` Q15.16 integer arithmetic (zero floats), `EpochBumpArena`, 2-bit ternary AbsMean, BITCOS, `int2-g32`, GGML `Q8_0`/`Q4_K`, WHT-16, `EngramHasher`, 4x4 Sinkhorn, plus [`ospop`](crates/kolibry-core/src/ospop.rs) (5-trit `pack5` codec, `Δ = 0.7·mean|w|` `i64` calibration, `qdelta` A6P `0..14` with L4 optimum, `TritFlipStats`, `ospop_diff_overlay_dot_q16`, and orthonormal block Hadamard `B ∈ {4,16,64,256}`) |
| [`kolibry-asm`](crates/kolibry-asm/src/lib.rs) | `#![cfg_attr(not(test), no_std)]` | Bare-metal inline `asm!` kernels: AArch64 4-row tiled NEON `sdot` with once-per-row `addv`, 1.6-bpw `pack5_ternary_gemv`, `tbl`+`sdot` `int2-g32`, `Q8_0` `sdot`, WHT-16, `steer_residual_add_q16`, baseline NEON fallback (`aarch64-unknown-none`), `x86_64` AVX2 `pshufb` & AVX-512 `vpdpbusd` |
| [`kolibry-tier`](crates/kolibry-tier/src/lib.rs) | `#![cfg_attr(not(test), no_std)]` | Zero-alloc `HotGpu` / `WarmRam` / `ColdStorage` LRU + demand-frequency MoE expert store (`TieredExpertStore`), Q15.16 top-K router, and [`SensitivityGate`](crates/kolibry-tier/src/sensitivity.rs) protecting high-KL / high-plasticity hubs (`L12`/`L13`/`L14`, attention `Q/K/O`) while routing resilient layers & `DownProj` to 1.6-bpw `ospop` `pack5` or A6P `Level 4` |
| [`kolibry-gguf`](crates/kolibry-gguf/src/lib.rs) | `#![cfg_attr(not(test), no_std)]` | Bounds-checked GGUF v2/v3 parser over `ReadAt` (supports slice, UEFI block I/O, or POSIX `pread`) and SafeTensors JSON header scanner |
| [`kolibry-gpu`](crates/kolibry-gpu/src/lib.rs) | `#![cfg_attr(not(feature = "std"), no_std)]` | `#![no_std]` AMD CDNA3 Type-3 `Pm4Ring`, NVIDIA CUDA `sm_89` kernels, and Apple Metal 2-row branchless ALU (`pack4` & exact `(v * 171u) >> 9u` `pack5`), single-CB GRPO diff overlay, and layerwise contrastive steering (`kolibry_steer_add_f32`) |
| [`kolibry-cli`](crates/kolibry-cli/src/main.rs) | `std` (0 external deps) | Zero-dependency runner and benchmark binary (`verify`, `inspect`, `ospop-audit`, `run`, `bench`) using a hybrid spin+`Condvar` worker pool and `pread` loaders |

## OmnispherePop GRPO Audit (`kolibry ospop-audit`)

Verified on real `Qwen2.5-1.5B` Layer-14 pre/post-Dr.-GRPO weights (`ospop_grpo_layer14.safetensors`, `65,536` F32 weights per tensor, `G=128`) directly against the installed `ospop` CLI:

- **Bit-exact oracle parity (`sp_diff = 0.00e0`, `mse_rel = 0.00e0`):**
  - `layer14.o_proj.base` (`ternary`): sparsity `42.624%`, MSE `7.1641e-5`, scale `[0.00791, 0.03350]`, `13,108 B` (`pack5`, `95.0%` smaller than `262,144 B` F32).
  - `layer14.o_proj.delta` (`ternary` RLVR diff patch): sparsity `41.878%`, MSE **`8.4386e-10`**, `13,108 B` (`base + ospop(delta)` diff overlay MSE `8.4386e-10`).
  - `layer14.o_proj.base` (`qdelta` A6P `Level 4`, `δ = 0.015625`): sparsity **`60.143%`**, MSE `7.9678e-5`, scale `[0.01615, 0.03377]`.
- **RLVR Trit-Flip Anatomy (`base` -> `grpo`):**
  - `o_proj`: `144 / 65536` flipped (`0.2197%`, `63` `0->±1`, `81` `±1->0`, **`0` direct `+1<->-1` sign flips**).
  - `down_proj`: `35 / 65536` flipped (`0.0534%`, `20` `0->±1`, `15` `±1->0`, **`0` direct `+1<->-1` sign flips**) — **4.11× higher RLVR plasticity in attention `o_proj` than MLP `down_proj`**.
- **Orthonormal Integer Block Hadamard Pre-Rotation (`hadamard_block_rotate_i64`):**
  - `layer14.o_proj.base`: Raw MSE `7.1641e-5` -> `WHT-64` **`6.9927e-5`** (`-2.39%` MSE).
  - `layer14.down_proj.base`: Raw MSE `1.4656e-4` -> `WHT-64` **`1.3271e-4`** (**`-9.45%` MSE**) with zero floating point.

## Apple M1 Max Observed Performance

Measured on Apple M1 Max (64 GB unified memory, macOS 27.2, `rustc 1.100.1`, `release` profile):

### Real SafeTensors CPU Decode (`eightb-nostd-rust-coder-ternary-engram-v1/model.safetensors`, L=8, D=512, F=1024, 4.03 MB)
- **Kolibry CPU (`aarch64-neon-4row-sdot`)**: **`306.29 tok/s`** (`3.26 ms/tok`, `256` tokens in `835.80 ms`).

### Part A — Isolated 2-Bit Ternary GEMV (`kolibry bench`)

| Shape | Weight MB | Scalar (`GB/s`) | ASM 1T (`GB/s`) | ASM 8T (`GB/s`) | Metal ALU 2-row (`GB/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `2048x2048` | `1.00 MB` | `663.8 us` (`1.6`) | `145.0 us` (`7.2`) | `121.3 us` (`8.6`) | **`77.1 us` (`13.6`)** |
| `6144x2048` | `3.00 MB` | `2033.4 us` (`1.5`) | `386.5 us` (`8.1`) | `169.3 us` (`18.6`) | **`86.7 us` (`36.3`)** |
| `11008x4096` | `10.75 MB` | `6979.3 us` (`1.6`) | `1666.9 us` (`6.8`) | `608.8 us` (`18.5`) | **`166.6 us` (`67.7`)** |
| `32000x4096` | `31.25 MB` | `21449.4 us` (`1.5`) | `7709.6 us` (`4.3`) | **`1237.9 us` (`26.5`)** | **`332.8 us` (`98.4`)** |

*Previous `colibri` M1 Max `32000x4096` baselines: C `20089.4 us` (`1.6 GB/s`), NEON `sdot` `6150.1 us` (`5.3 GB/s`), Metal `497.5 us` (`65.9 GB/s`).*

### Part B — Real 3-Tier Expert Caching + POSIX `pread` Streaming (`qwen3.6-35b-a3b-coding-mtp-q4_K_M.gguf`)
- File: `20.22 GiB`, `41` layers, `256` experts/layer, top-`8` active, `576.0 KiB`/expert
- `96` tokens (`31,488` requests): `28,864` Hot + `1,312` Warm + `1,312` Cold `pread` (`738.0 MiB` streamed) — **`95.83%` hit rate at `188.87 tok/s`** (`5.29 ms/tok`).

### Part C — End-to-End Resident Transformer Decode

| Model | Active Weights | Wt MB | Kolibry CPU (`tok/s`) | Kolibry Metal 1-CB (`tok/s`) | Prior `colibri` Metal 1-CB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `eightb-8L` | `0.02B` | `5.0 MB` | **`458.25`** (`2.4 GB/s`) | `172.38` (`0.9 GB/s`) | `263.26` |
| `1.5B-ternary` | `1.20B` | `285.6 MB` | **`20.48`** (`6.1 GB/s`) | `64.99` (`19.5 GB/s`, `139.70` in Part D) | `64.91` (`18.6 GB/s`) |
| `3B-active-MoE` | `1.98B` | `472.3 MB` | **`17.30`** (`8.6 GB/s`) | **`92.75`** (`45.9 GB/s`) | `43.31` (`21.6 GB/s`) |
| `7B-ternary` | `5.80B` | `1383.2 MB` | **`9.32`** (`13.5 GB/s`) | **`50.88`** (`73.8 GB/s`) | `35.00` (`50.8 GB/s`) |

### Part D — `ospop` 1.6-bpw `pack5`, Diff Overlay, & L22 Steering
- **`32000x4096` `pack5` (`25.02 MB`, 20% smaller than `31.25 MB` `pack4`):**
  - Scalar: `170691.1 us` (`0.2 GB/s`) | ASM-1T: `19314.5 us` (`1.4 GB/s`) | ASM-8T: `3959.8 us` (`6.6 GB/s`) | Metal `pack5` ALU: **`434.3 us` (`60.4 GB/s`)**
  - Single-CB GRPO Diff Overlay (`Base_pack5 + dW_pack5`): **`1383.8 us` (`37.9 GB/s`)**
- **`1.5B-ternary` L22 Contrastive Activation Steering (`α = 2.0`, 1-CB):**
  - Base: `7.16 ms` (`139.70 tok/s`, `41.8 GB/s`) | L22 Steered: **`7.03 ms` (`142.19 tok/s`, `42.6 GB/s`)** (zero measurable steering latency cost)

## Build, Verify, & Run

```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

RUSTFLAGS="" cargo check --target aarch64-unknown-none \
  -p kolibry-core -p kolibry-asm -p kolibry-tier -p kolibry-gguf -p kolibry-gpu \
  --no-default-features

RUSTFLAGS="" cargo check --target x86_64-apple-darwin -p kolibry-core -p kolibry-asm -p kolibry-tier -p kolibry-gguf
RUSTFLAGS="-C target-feature=+avx2" cargo check --target x86_64-apple-darwin -p kolibry-asm
RUSTFLAGS="-C target-feature=+avx512f,+avx512bw,+avx512vnni" cargo check --target x86_64-apple-darwin -p kolibry-asm

cargo build --release -p kolibry-cli
cargo run --release -p kolibry-cli -- verify
cargo run --release -p kolibry-cli -- ospop-audit
cargo run --release -p kolibry-cli -- bench
```

## DyadLang Verification & `g8t.is` Capsules (`docs/dyad/`, `v0.2.2`)

Formally modeled (`KolibryTieredMoE`) and verified with `DyadZeroToHero v0.2.2` (`ModelingToolkit` `Tsit5` + causal graph audit) and [`g8t.is`](https://g8t.is/g8t/leaderboard):

- Model & causal graph: [`docs/dyad/kolibry_tiered_moe.dyad`](./docs/dyad/kolibry_tiered_moe.dyad) · [`docs/dyad/kolibry_tiered_moe_graph.svg`](./docs/dyad/kolibry_tiered_moe_graph.svg)
- Summary & verification receipt: [`docs/dyad/README.md`](./docs/dyad/README.md) · [`docs/dyad/verification_receipt.json`](./docs/dyad/verification_receipt.json)
- `g8t.is` verified capsule: `kolibry_tiered_moe_gate_q16` (`(i64,i64,u32)->i64`, ID `fd31c7c01fa73078e905a23101685d5b`, `1/1` cycles/op, `23 B` `.text`, `7` ASM insns, `500 FKN`)

## License

Apache-2.0
