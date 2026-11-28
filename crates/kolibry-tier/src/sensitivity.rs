//! `#![no_std]` zero-allocation Finding 2 sensitivity-gated hybrid precision router.
//!
//! Protects high-KL and high-RLVR-plasticity reasoning hubs (`L12`/`L13`/`L14`, attention `Q/K/O`)
//! while safely routing resilient layers & `DownProj` to 1.6-bpw `ospop` `pack5` or A6P `Level 4`.

/// Transformer linear projection kind ordered by observed RLVR trit-flip plasticity.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ProjectionKind {
    QProj = 0,
    KProj = 1,
    VProj = 2,
    OProj = 3,
    GateProj = 4,
    UpProj = 5,
    DownProj = 6,
}

impl ProjectionKind {
    /// Observed RLVR plasticity intensity in basis points of 1% (`0.001%` units -> 0.162% = 162).
    #[inline]
    pub const fn plasticity_weight_bps(self) -> u16 {
        match self {
            Self::KProj => 162,
            Self::QProj => 160,
            Self::OProj => 160,
            Self::VProj => 136,
            Self::GateProj => 133,
            Self::UpProj => 133,
            Self::DownProj => 60,
        }
    }
}

/// Target weight encoding precision selected for a `(layer, projection)` tensor.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PrecisionTier {
    HighPrecisionFp16,
    Int8OrQ4K,
    OspopPack5Ternary,
    OspopQDeltaA6PL4,
}

/// Per-layer KL divergence (`Q15.16`) and RLVR trit-flip rate (`ppm`) profile.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerSensitivity {
    pub kl_q16: u32,
    pub trit_flip_ppm: u32,
}

/// Fixed-capacity hybrid precision gate (`#![no_std]`, zero heap allocation).
pub struct SensitivityGate<const MAX_LAYERS: usize> {
    layers: [LayerSensitivity; MAX_LAYERS],
    recorded_layers: usize,
    kl_protect_threshold_q16: u32,
    kl_mid_threshold_q16: u32,
    flip_protect_ppm: u32,
}

impl<const MAX_LAYERS: usize> SensitivityGate<MAX_LAYERS> {
    pub const fn new(
        kl_protect_threshold_q16: u32,
        kl_mid_threshold_q16: u32,
        flip_protect_ppm: u32,
    ) -> Self {
        Self {
            layers: [LayerSensitivity {
                kl_q16: 0,
                trit_flip_ppm: 0,
            }; MAX_LAYERS],
            recorded_layers: 0,
            kl_protect_threshold_q16,
            kl_mid_threshold_q16,
            flip_protect_ppm,
        }
    }

    pub fn record(&mut self, layer: usize, sens: LayerSensitivity) {
        if layer < MAX_LAYERS {
            self.layers[layer] = sens;
            if layer + 1 > self.recorded_layers {
                self.recorded_layers = layer + 1;
            }
        }
    }

    #[inline]
    pub fn layer(&self, layer: usize) -> Option<LayerSensitivity> {
        if layer < self.recorded_layers {
            Some(self.layers[layer])
        } else {
            None
        }
    }

    /// Classify the safest high-compression `PrecisionTier` for `(layer, proj)`.
    pub fn classify(&self, layer: usize, proj: ProjectionKind) -> PrecisionTier {
        if layer >= MAX_LAYERS || layer >= self.recorded_layers {
            return PrecisionTier::HighPrecisionFp16;
        }
        let s = self.layers[layer];

        if s.kl_q16 >= self.kl_protect_threshold_q16 {
            return PrecisionTier::HighPrecisionFp16;
        }
        if s.trit_flip_ppm >= self.flip_protect_ppm && !matches!(proj, ProjectionKind::DownProj) {
            return PrecisionTier::HighPrecisionFp16;
        }

        if s.kl_q16 >= self.kl_mid_threshold_q16 {
            if proj.plasticity_weight_bps() >= 160 {
                PrecisionTier::HighPrecisionFp16
            } else if matches!(proj, ProjectionKind::DownProj) {
                PrecisionTier::OspopQDeltaA6PL4
            } else {
                PrecisionTier::Int8OrQ4K
            }
        } else {
            PrecisionTier::OspopPack5Ternary
        }
    }

    /// True if layer benefits from lightweight 1.58-bit `ospop(ΔW)` RLVR diff patching (Finding 1).
    #[inline]
    pub fn recommends_diff_patch(&self, layer: usize) -> bool {
        if layer >= self.recorded_layers {
            return false;
        }
        let s = self.layers[layer];
        s.trit_flip_ppm > 0 && s.kl_q16 < self.kl_protect_threshold_q16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kolibry_core::Q16_ONE;

    #[test]
    fn qwen25_hub_overlap_sensitivity_gating() {
        assert!(ProjectionKind::KProj.plasticity_weight_bps() > ProjectionKind::DownProj.plasticity_weight_bps());

        let q16 = |v: f32| -> u32 { (v * (Q16_ONE as f32)) as u32 };
        // Protect KL >= 1.0, mid band >= 0.25, RLVR hub threshold 1200 ppm (0.120%)
        let mut gate = SensitivityGate::<32>::new(q16(1.0), q16(0.25), 1200);

        for l in 0..28 {
            gate.record(
                l,
                LayerSensitivity {
                    kl_q16: q16(0.50),
                    trit_flip_ppm: 800,
                },
            );
        }
        // Observed top KL + top flip hubs (Finding 2)
        gate.record(0, LayerSensitivity { kl_q16: q16(4.07), trit_flip_ppm: 900 });
        gate.record(2, LayerSensitivity { kl_q16: q16(3.06), trit_flip_ppm: 950 });
        gate.record(6, LayerSensitivity { kl_q16: q16(3.19), trit_flip_ppm: 1000 });
        gate.record(12, LayerSensitivity { kl_q16: q16(3.08), trit_flip_ppm: 1210 });
        gate.record(13, LayerSensitivity { kl_q16: q16(4.089), trit_flip_ppm: 1210 });
        gate.record(14, LayerSensitivity { kl_q16: q16(3.46), trit_flip_ppm: 1260 });
        gate.record(16, LayerSensitivity { kl_q16: q16(0.80), trit_flip_ppm: 1240 });

        // Observed lowest-KL resilient layers (Finding 2)
        for &low in &[7usize, 9, 20, 25, 26] {
            gate.record(low, LayerSensitivity { kl_q16: q16(0.11), trit_flip_ppm: 700 });
        }

        assert_eq!(gate.classify(13, ProjectionKind::KProj), PrecisionTier::HighPrecisionFp16);
        assert_eq!(gate.classify(14, ProjectionKind::QProj), PrecisionTier::HighPrecisionFp16);
        assert_eq!(gate.classify(16, ProjectionKind::KProj), PrecisionTier::HighPrecisionFp16);
        assert_eq!(gate.classify(16, ProjectionKind::DownProj), PrecisionTier::OspopQDeltaA6PL4);

        for &low in &[7usize, 9, 20, 25, 26] {
            assert_eq!(
                gate.classify(low, ProjectionKind::UpProj),
                PrecisionTier::OspopPack5Ternary
            );
            assert!(gate.recommends_diff_patch(low));
        }
    }
}
