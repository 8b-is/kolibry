//! Three-tier hierarchical MoE expert store (`HotGpu` -> `WarmRam` -> `ColdStorage`)
//! with active lease pinning, scan-resistant eviction, and Markov next-layer prefetch.

use crate::policy::DemandFrequencyPolicy;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Tier {
    HotGpu,
    WarmRam,
    ColdStorage,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ExpertSlotLease {
    pub key_index: usize,
    pub tier: Tier,
    pub slot: usize,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct TierStats {
    pub requests: u64,
    pub hot_hits: u64,
    pub warm_hits: u64,
    pub cold_misses: u64,
    pub promotions_to_hot: u64,
    pub bytes_streamed_cold: u64,
}

impl TierStats {
    /// Combined Hot + Warm hit ratio in integer basis points (`0..=10_000`).
    #[inline]
    pub const fn hit_rate_bps(&self) -> u32 {
        if self.requests == 0 {
            return 0;
        }
        let hits = self.hot_hits.saturating_add(self.warm_hits);
        ((hits.saturating_mul(10_000)) / self.requests) as u32
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct SlotEntry {
    occupied: bool,
    key_index: usize,
    leases: u16,
    last_touch_tick: u64,
}

/// Fixed-capacity `#![no_std]` 3-tier MoE expert residency manager.
pub struct TieredExpertStore<const HOT: usize, const WARM: usize, const MAX_KEYS: usize> {
    hot: [SlotEntry; HOT],
    warm: [SlotEntry; WARM],
    policy: DemandFrequencyPolicy<MAX_KEYS>,
    experts_per_layer: usize,
    expert_bytes: u64,
    tick: u64,
    stats: TierStats,
    markov_prev: [i16; 64],
    markov_next: [u16; MAX_KEYS],
}

impl<const HOT: usize, const WARM: usize, const MAX_KEYS: usize>
    TieredExpertStore<HOT, WARM, MAX_KEYS>
{
    pub fn new(experts_per_layer: usize, expert_bytes: u64, age_interval: u64) -> Self {
        Self {
            hot: [SlotEntry::default(); HOT],
            warm: [SlotEntry::default(); WARM],
            policy: DemandFrequencyPolicy::new(age_interval),
            experts_per_layer: experts_per_layer.max(1),
            expert_bytes,
            tick: 0,
            stats: TierStats::default(),
            markov_prev: [-1; 64],
            markov_next: [u16::MAX; MAX_KEYS],
        }
    }

    #[inline]
    pub fn stats(&self) -> TierStats {
        self.stats
    }

    #[inline]
    pub fn key_index(&self, key: ExpertKey) -> Option<usize> {
        let idx = (key.layer as usize)
            .checked_mul(self.experts_per_layer)?
            .checked_add(key.expert as usize)?;
        (idx < MAX_KEYS).then_some(idx)
    }

    #[inline]
    pub fn resident_tier(&self, key: ExpertKey) -> Tier {
        let Some(kidx) = self.key_index(key) else {
            return Tier::ColdStorage;
        };
        if self.hot.iter().any(|s| s.occupied && s.key_index == kidx) {
            Tier::HotGpu
        } else if self.warm.iter().any(|s| s.occupied && s.key_index == kidx) {
            Tier::WarmRam
        } else {
            Tier::ColdStorage
        }
    }

    /// Suggested next-layer expert ID from online 1st-order Markov tracking.
    #[inline]
    pub fn markov_predict_next(&self, key: ExpertKey) -> Option<u16> {
        let kidx = self.key_index(key)?;
        let nxt = self.markov_next[kidx];
        (nxt != u16::MAX).then_some(nxt)
    }

    fn pick_victim<const N: usize>(&self, slots: &[SlotEntry; N]) -> Option<usize> {
        let mut empty_idx = None;
        let mut best_victim = None;
        let mut best_score = u32::MAX;
        let mut best_tick = u64::MAX;

        for (i, s) in slots.iter().enumerate() {
            if !s.occupied {
                empty_idx = Some(i);
                break;
            }
            if s.leases > 0 {
                continue;
            }
            let sc = self.policy.score(s.key_index);
            if best_victim.is_none() || sc < best_score || (sc == best_score && s.last_touch_tick < best_tick) {
                best_victim = Some(i);
                best_score = sc;
                best_tick = s.last_touch_tick;
            }
        }
        empty_idx.or(best_victim)
    }

    /// Lookup and acquire an active lease on `key`, updating Markov transitions and
    /// performing demand-driven Cold -> Warm admission and Warm -> Hot promotion.
    pub fn acquire(&mut self, key: ExpertKey) -> Option<ExpertSlotLease> {
        let kidx = self.key_index(key)?;
        self.tick = self.tick.wrapping_add(1);
        self.stats.requests += 1;
        let _score = self.policy.touch(kidx, true);

        let layer_slot = (key.layer as usize) % self.markov_prev.len();
        if key.layer > 0 {
            let prev_layer_slot = ((key.layer as usize) - 1) % self.markov_prev.len();
            let prev_e = self.markov_prev[prev_layer_slot];
            if prev_e >= 0 {
                let prev_k = ((key.layer as usize) - 1) * self.experts_per_layer + (prev_e as usize);
                if prev_k < MAX_KEYS {
                    self.markov_next[prev_k] = key.expert;
                }
            }
        }
        self.markov_prev[layer_slot] = key.expert as i16;

        // 1. Check Hot GPU tier.
        for (i, s) in self.hot.iter_mut().enumerate() {
            if s.occupied && s.key_index == kidx {
                s.leases += 1;
                s.last_touch_tick = self.tick;
                self.stats.hot_hits += 1;
                return Some(ExpertSlotLease {
                    key_index: kidx,
                    tier: Tier::HotGpu,
                    slot: i,
                });
            }
        }

        // 2. Check Warm RAM tier; promote to Hot GPU if empty or strictly higher demand score.
        if let Some(w_idx) = self.warm.iter().position(|s| s.occupied && s.key_index == kidx) {
            self.stats.warm_hits += 1;
            if let Some(h_idx) = self.pick_victim(&self.hot) {
                let h_slot = self.hot[h_idx];
                if !h_slot.occupied {
                    self.warm[w_idx] = SlotEntry::default();
                    self.hot[h_idx] = SlotEntry {
                        occupied: true,
                        key_index: kidx,
                        leases: 1,
                        last_touch_tick: self.tick,
                    };
                    self.stats.promotions_to_hot += 1;
                    return Some(ExpertSlotLease {
                        key_index: kidx,
                        tier: Tier::HotGpu,
                        slot: h_idx,
                    });
                } else if self.warm[w_idx].leases == 0
                    && self.policy.should_admit(kidx, h_slot.key_index)
                {
                    let demoted = h_slot;
                    self.hot[h_idx] = SlotEntry {
                        occupied: true,
                        key_index: kidx,
                        leases: 1,
                        last_touch_tick: self.tick,
                    };
                    self.warm[w_idx] = SlotEntry {
                        occupied: true,
                        key_index: demoted.key_index,
                        leases: 0,
                        last_touch_tick: demoted.last_touch_tick,
                    };
                    self.stats.promotions_to_hot += 1;
                    return Some(ExpertSlotLease {
                        key_index: kidx,
                        tier: Tier::HotGpu,
                        slot: h_idx,
                    });
                }
            }
            self.warm[w_idx].leases += 1;
            self.warm[w_idx].last_touch_tick = self.tick;
            return Some(ExpertSlotLease {
                key_index: kidx,
                tier: Tier::WarmRam,
                slot: w_idx,
            });
        }

        // 3. Cold NVMe miss: stream bytes and admit into an unleased Warm RAM slot.
        self.stats.cold_misses += 1;
        self.stats.bytes_streamed_cold = self.stats.bytes_streamed_cold.saturating_add(self.expert_bytes);
        if let Some(w_idx) = self.pick_victim(&self.warm) {
            self.warm[w_idx] = SlotEntry {
                occupied: true,
                key_index: kidx,
                leases: 1,
                last_touch_tick: self.tick,
            };
            return Some(ExpertSlotLease {
                key_index: kidx,
                tier: Tier::WarmRam,
                slot: w_idx,
            });
        }
        None
    }

    pub fn release(&mut self, lease: ExpertSlotLease) {
        match lease.tier {
            Tier::HotGpu if lease.slot < HOT => {
                let s = &mut self.hot[lease.slot];
                if s.occupied && s.key_index == lease.key_index && s.leases > 0 {
                    s.leases -= 1;
                }
            }
            Tier::WarmRam if lease.slot < WARM => {
                let s = &mut self.warm[lease.slot];
                if s.occupied && s.key_index == lease.key_index && s.leases > 0 {
                    s.leases -= 1;
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::route_topk_q16;
    use kolibry_core::Q16_ONE;

    #[test]
    fn scan_resistant_admission_and_lease_pinning() {
        let mut store: TieredExpertStore<2, 4, 64> = TieredExpertStore::new(16, 1_048_576, 4);

        // Pin hot expert (0, 1) and warm up (0, 2) so both sit in Hot tier with high demand score.
        let k1 = ExpertKey { layer: 0, expert: 1 };
        let k2 = ExpertKey { layer: 0, expert: 2 };
        for _ in 0..8 {
            let l1 = store.acquire(k1).unwrap();
            store.release(l1);
            let l2 = store.acquire(k2).unwrap();
            store.release(l2);
        }
        // Repeated scan over cold experts must not bypass hot experts while cold score <= hot score.
        let k_cold = ExpertKey { layer: 0, expert: 10 };
        let lc = store.acquire(k_cold).unwrap();
        assert_eq!(lc.tier, Tier::WarmRam);
        // Active lease protects Warm slot from eviction until released!
        for e in 11..15 {
            let lx = store.acquire(ExpertKey { layer: 0, expert: e }).unwrap();
            assert_ne!(lx.slot, lc.slot);
            store.release(lx);
        }
        store.release(lc);
        assert_eq!(store.resident_tier(k1), Tier::HotGpu);
    }

    #[test]
    fn topk_q16_deterministic_ties_and_norm() {
        let logits = [100, 500, 500, -200, 300];
        let mut ids = [0u16; 3];
        let mut wts = [0i32; 3];
        let n = route_topk_q16(&logits, 3, &mut ids, &mut wts);
        assert_eq!(n, 3);
        assert_eq!(ids, [1, 2, 4]);
        let sum: i32 = wts.iter().sum();
        assert_eq!(sum, Q16_ONE);
    }
}
