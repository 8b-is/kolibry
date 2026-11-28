//! Scan-resistant epoch-aging demand-frequency cache admission policy (`#![no_std]`).
//!
//! Pure zero-allocation port of Colibri's `QwenCachePolicy`: frequency evidence halves
//! per aging interval, pending counts are isolated until epoch completion, and replacement
//! requires strictly greater score (`candidate > victim`) to prevent scan thrashing.

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PolicyHistory {
    pub epoch: u64,
    pub frequency: u32,
    pub pending: u32,
}

#[derive(Clone, Debug)]
pub struct DemandFrequencyPolicy<const MAX_KEYS: usize> {
    history: [PolicyHistory; MAX_KEYS],
    age_interval: u64,
    references: u64,
    epoch: u64,
}

impl<const MAX_KEYS: usize> DemandFrequencyPolicy<MAX_KEYS> {
    pub const fn new(age_interval: u64) -> Self {
        Self {
            history: [PolicyHistory {
                epoch: 0,
                frequency: 0,
                pending: 0,
            }; MAX_KEYS],
            age_interval: if age_interval == 0 { 1 } else { age_interval },
            references: 0,
            epoch: 0,
        }
    }

    #[inline]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn score(&self, key: usize) -> u32 {
        if key >= MAX_KEYS {
            return 0;
        }
        let h = &self.history[key];
        let age = self.epoch.saturating_sub(h.epoch);
        if age == 0 {
            return h.frequency;
        }
        let completed = ((h.frequency as u64) >> 1).saturating_add(h.pending as u64);
        let sc = if completed > u32::MAX as u64 {
            u32::MAX
        } else {
            completed as u32
        };
        if age > 32 {
            0
        } else {
            sc >> ((age - 1) as u32)
        }
    }

    fn advance(&mut self) {
        if self.references + 1 < self.age_interval {
            self.references += 1;
            return;
        }
        self.references = 0;
        if self.epoch == u64::MAX {
            for k in 0..MAX_KEYS {
                let sc = self.score(k);
                if self.history[k].epoch != self.epoch {
                    self.history[k].pending = 0;
                }
                self.history[k].frequency = sc;
                self.history[k].epoch = 0;
            }
            self.epoch = 0;
        }
        self.epoch += 1;
    }

    /// Record demand (`demand == true`) or passive prefetch (`demand == false`) and
    /// return the key's current completed-epoch retention score.
    pub fn touch(&mut self, key: usize, demand: bool) -> u32 {
        if key >= MAX_KEYS {
            return 0;
        }
        if !demand {
            return self.score(key);
        }
        let sc = self.score(key);
        let h = &mut self.history[key];
        if h.epoch != self.epoch {
            h.frequency = sc;
            h.pending = 0;
            h.epoch = self.epoch;
        }
        h.pending = h.pending.saturating_add(1);
        self.advance();
        self.score(key)
    }

    /// Strictly greater check (`candidate > victim`) preventing one-hit scan replacement.
    #[inline]
    pub fn should_admit(&self, candidate: usize, victim: usize) -> bool {
        candidate < MAX_KEYS && victim < MAX_KEYS && self.score(candidate) > self.score(victim)
    }
}
