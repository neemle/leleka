//! `LELEKA_VERIFY_PROFILE=1` GPU-stage report (verify.cpp `profile_report` and
//! the stamp accumulation at the end of `run`). Pure accumulation: the device
//! stamp buffer is read by the Verifier after its genuine post-window fences.

/// Stamps per layer (slot 32 would alias the next layer's slot 0: D8).
pub const PROFILE_STAMPS_PER_LAYER: usize = 33;
const NAMES: [&str; PROFILE_STAMPS_PER_LAYER] = [
    "-",
    "hc-read0",
    "q8+qkv/q-idx gemv",
    "conv",
    "ab",
    "z",
    "rec",
    "q8+kv-idx",
    "k/v+norm-rope",
    "kv+idx append",
    "q+q-idx",
    "scores+topk",
    "kv-resolve",
    "attention",
    "gate",
    "",
    "out-proj",
    "hc-read1+router",
    "shared+quant",
    "waitA",
    "VRAM hits",
    "waitB",
    "PCIe grp",
    "waitCPU",
    "copy+combine",
    "(gap)",
    "head",
    "  hc0 norm",
    "  hc0 down",
    "  hc0 up",
    "",
    "",
    "",
];

/// Device stamp words for a whole-model window: `layers * 33 + 4`.
pub fn profile_stamp_words(layers: usize) -> usize {
    layers * PROFILE_STAMPS_PER_LAYER + 4
}
/// Stamp slot of layer `l`, stage `i`. The head stamps use `l == layers`.
pub fn profile_stamp_slot(layer: usize, stage: usize) -> usize {
    layer * PROFILE_STAMPS_PER_LAYER + stage
}

#[derive(Clone)]
pub struct OriginalVerifyProfile {
    // [GDN / QSA layers][stage], nanoseconds
    sum: [[f64; PROFILE_STAMPS_PER_LAYER]; 2],
    windows: u64,
}

impl Default for OriginalVerifyProfile {
    fn default() -> Self {
        Self { sum: [[0.0; PROFILE_STAMPS_PER_LAYER]; 2], windows: 0 }
    }
}

/// A slot no kernel stamped is 0 and its unsigned difference would wrap; a
/// missing or out-of-order stamp contributes nothing (D8).
fn gap(to: u64, from: u64) -> f64 {
    if from != 0 && to != 0 && to >= from { (to - from) as f64 } else { 0.0 }
}

impl OriginalVerifyProfile {
    pub fn windows(&self) -> u64 {
        self.windows
    }
    /// Fold in one single-group window. `stamps` is the whole device buffer
    /// (`profile_stamp_words(layers)`), `qsa(l)` says whether layer `l` is QSA.
    pub fn add_window(&mut self, stamps: &[u64], layers: usize, qsa: impl Fn(usize) -> bool) {
        if stamps.len() < profile_stamp_words(layers) || layers == 0 {
            return;
        }
        let at = |l: usize, i: usize| stamps[profile_stamp_slot(l, i)];
        for l in 0..layers {
            self.add_layer(&at, (l, layers), usize::from(qsa(l)));
        }
        self.sum[0][26] += gap(at(layers, 1), at(layers, 0));
        self.windows += 1;
    }
    /// Folds layer `l` of `layers` (of the given `kind`) into the sums.
    fn add_layer(&mut self, at: &impl Fn(usize, usize) -> u64, (l, layers): (usize, usize), kind: usize) {
        let mut prev = at(l, 0);
        for i in 1..=24 {
            let x = at(l, i);
            if x == 0 || x < prev {
                continue;
            }
            self.sum[kind][i] += (x - prev) as f64;
            prev = x;
        }
        if l + 1 < layers {
            self.sum[kind][25] += gap(at(l + 1, 0), at(l, 24));
        }
        let dn = gap(at(l, 27), at(l, 0));
        let dd = gap(at(l, 28), at(l, 27));
        let du = gap(at(l, 1), at(l, 28));
        if dn > 0.0 && dd > 0.0 && du > 0.0 {
            // the split exists: show it split, not twice
            self.sum[kind][27] += dn;
            self.sum[kind][28] += dd;
            self.sum[kind][29] += du;
            self.sum[kind][1] -= gap(at(l, 1), at(l, 0));
        }
    }
    /// One line; empty when nothing was accumulated. Resets, like Original.
    pub fn report(&mut self) -> String {
        if self.windows == 0 {
            return String::new();
        }
        let per = self.windows as f64;
        let mut out = String::new();
        let mut total = 0.0;
        for (k, sums) in self.sum.iter().enumerate() {
            out += if k == 0 { " GDN layers:" } else { " | QSA layers:" };
            for (name, &sum) in NAMES.iter().zip(sums) {
                if sum <= 0.0 {
                    continue;
                }
                total += sum;
                out += &format!(" {} {:.2}", name, sum / 1e6 / per);
            }
        }
        out += &format!(" | total {:.2} ms/window over {} windows", total / 1e6 / per, self.windows);
        *self = Self::default();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamps(layers: usize) -> Vec<u64> {
        vec![0; profile_stamp_words(layers)]
    }
    fn set(s: &mut [u64], l: usize, i: usize, v: u64) {
        s[profile_stamp_slot(l, i)] = v;
    }

    #[test]
    fn empty_profile_reports_nothing() {
        assert_eq!(OriginalVerifyProfile::default().report(), "");
    }

    #[test]
    fn accumulates_stage_deltas_and_resets() {
        let mut s = stamps(2);
        // GDN layer 0: 1_000_000 ns stages 0..3, then QSA layer 1
        for (i, v) in [(0, 1_000), (1, 2_001_000), (2, 5_001_000), (24, 7_001_000)] {
            set(&mut s, 0, i, v);
        }
        set(&mut s, 1, 0, 7_501_000); // gap from layer 0's slot 24: 500_000 ns
        set(&mut s, 1, 13, 8_501_000);
        set(&mut s, 2, 0, 9_000_000);
        set(&mut s, 2, 1, 11_000_000);
        let mut p = OriginalVerifyProfile::default();
        p.add_window(&s, 2, |l| l == 1);
        assert_eq!(p.windows(), 1);
        let line = p.report();
        assert!(line.starts_with(" GDN layers: hc-read0 2.00 q8+qkv/q-idx gemv 3.00"), "{line}");
        assert!(line.contains("(gap) 0.50"), "{line}");
        assert!(line.contains(" | QSA layers: attention 1.00"), "{line}");
        assert!(line.contains("head 2.00"), "{line}");
        assert!(line.ends_with("ms/window over 1 windows"), "{line}");
        assert_eq!(p.windows(), 0);
        assert_eq!(p.report(), "");
    }

    #[test]
    fn missing_or_out_of_order_stamps_contribute_nothing() {
        let mut s = stamps(1);
        set(&mut s, 0, 0, 1_000);
        set(&mut s, 0, 1, 500); // earlier than its predecessor: skipped
        set(&mut s, 0, 2, 7_001_000);
        let mut p = OriginalVerifyProfile::default();
        p.add_window(&s, 1, |_| false);
        let line = p.report();
        assert!(!line.contains("hc-read0"), "{line}");
        assert!(line.contains("q8+qkv/q-idx gemv 7.00"), "{line}");
        // no head stamps: no ~1e19 ns wrap
        assert!(!line.contains("head"), "{line}");
    }

    #[test]
    fn hc_read_split_is_shown_split_not_twice() {
        let mut s = stamps(1);
        set(&mut s, 0, 0, 1_000_000);
        set(&mut s, 0, 27, 2_000_000);
        set(&mut s, 0, 28, 4_000_000);
        set(&mut s, 0, 1, 7_000_000);
        let mut p = OriginalVerifyProfile::default();
        p.add_window(&s, 1, |_| false);
        // stage 1 delta (6 ms from slot 0) is removed by the split, then re-added
        // as norm 1 + down 2 + up 3 = the same 6 ms shown in three parts.
        let line = p.report();
        assert!(line.contains("  hc0 norm 1.00"), "{line}");
        assert!(line.contains("  hc0 down 2.00"), "{line}");
        assert!(line.contains("  hc0 up 3.00"), "{line}");
        assert!(!line.contains("hc-read0 6.00"), "{line}");
    }

    #[test]
    fn short_stamp_buffer_is_ignored() {
        let mut p = OriginalVerifyProfile::default();
        p.add_window(&[0; 10], 2, |_| false);
        assert_eq!(p.windows(), 0);
    }
}
