//! `kolibry-tier`: `#![no_std]`, zero-heap-allocation 3-tier MoE expert hierarchy
//! (`HotGpu` / `WarmRam` / `ColdStorage`), scan-resistant demand-frequency policy,
//! active lease manager, Markov next-layer prefetcher, and integer Top-K MoE router.

#![cfg_attr(not(test), no_std)]

pub mod policy;
pub mod router;
pub mod sensitivity;
pub mod store;

pub use policy::*;
pub use router::*;
pub use sensitivity::*;
pub use store::*;
