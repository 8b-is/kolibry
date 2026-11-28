//! Pure-integer Q15.16 sparse Top-K MoE router (`#![no_std]`, zero heap allocations).

use kolibry_core::Q16_ONE;

/// Select the top `k <= MAX_K` experts from `logits_q16` with deterministic lower-ID
/// tie breaking and normalized positive Q15.16 routing weights summing to `Q16_ONE`.
pub fn route_topk_q16<const MAX_K: usize>(
    logits_q16: &[i32],
    k: usize,
    out_ids: &mut [u16; MAX_K],
    out_weights_q16: &mut [i32; MAX_K],
) -> usize {
    let want = k.min(MAX_K).min(logits_q16.len());
    if want == 0 {
        return 0;
    }

    let mut chosen_vals = [i32::MIN; MAX_K];
    let mut selected = 0usize;

    for (idx, &val) in logits_q16.iter().enumerate() {
        let id = idx as u16;
        if selected < want {
            chosen_vals[selected] = val;
            out_ids[selected] = id;
            selected += 1;
            // Bubble up to keep sorted descending by (val, !id).
            let mut j = selected - 1;
            while j > 0 {
                let prev = j - 1;
                let better = chosen_vals[j] > chosen_vals[prev]
                    || (chosen_vals[j] == chosen_vals[prev] && out_ids[j] < out_ids[prev]);
                if !better {
                    break;
                }
                chosen_vals.swap(j, prev);
                out_ids.swap(j, prev);
                j = prev;
            }
        } else {
            let last = want - 1;
            let beats_worst = val > chosen_vals[last]
                || (val == chosen_vals[last] && id < out_ids[last]);
            if beats_worst {
                chosen_vals[last] = val;
                out_ids[last] = id;
                let mut j = last;
                while j > 0 {
                    let prev = j - 1;
                    let better = chosen_vals[j] > chosen_vals[prev]
                        || (chosen_vals[j] == chosen_vals[prev] && out_ids[j] < out_ids[prev]);
                    if !better {
                        break;
                    }
                    chosen_vals.swap(j, prev);
                    out_ids.swap(j, prev);
                    j = prev;
                }
            }
        }
    }

    // ReLU-shifted normalized linear weights in Q15.16 over selected logits (overflow-free).
    let min_v = chosen_vals[selected - 1] as i64;
    let mut sum_pos = 0i64;
    let mut shifted = [0i64; MAX_K];
    for i in 0..selected {
        let s = ((chosen_vals[i] as i64) - min_v) + (Q16_ONE as i64 >> 2);
        shifted[i] = s.max(1);
        sum_pos += shifted[i];
    }
    let mut rem = Q16_ONE;
    for i in 0..selected {
        if i + 1 == selected {
            out_weights_q16[i] = rem.max(0);
        } else {
            let w = ((shifted[i] * (Q16_ONE as i64) + (sum_pos >> 1)) / sum_pos) as i32;
            out_weights_q16[i] = w;
            rem -= w;
        }
    }
    selected
}
