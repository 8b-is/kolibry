//! `kolibry-gguf`: `#![no_std]`, zero-heap-allocation bounds-checked parsers for
//! GGUF v2/v3 model containers and Safetensors headers via `ReadAt`.

#![cfg_attr(not(test), no_std)]

pub mod gguf;
pub mod safetensors;

pub use gguf::*;
pub use safetensors::*;
