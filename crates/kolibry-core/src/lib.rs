//! `kolibry-core`: `#![no_std]`, zero-float, zero-heap-allocation substrate for Kolibry.
//!
//! Provides exact coprime `Ratio` & Q15.16 fixed-point arithmetic, lock-free epoch
//! bump arenas (`EpochBumpArena`), scalar quantization oracles for MLX-QUANT 2-bit
//! ternary, BITCOS sparse ternary, Colibri Lloyd-Max `int2-g32`, GGML `Q8_0`/`Q4_K`,
//! H-BitLinear WHT, and BeeHive Engram/mHC primitives.

#![cfg_attr(not(test), no_std)]

pub mod arena;
pub mod ospop;
pub mod quant;
pub mod ratio;

pub use arena::*;
pub use ospop::*;
pub use quant::*;
pub use ratio::*;
