//! Lock-free fixed-bucket histogram with Prometheus text exposition. Labels are never dynamic: a caller owns one
//! histogram per (small, fixed) label value, so cardinality is decided at compile time.
use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};

pub struct Histogram {
    bounds: &'static [f64],
    /// One counter per bound plus the `+Inf` bucket; each counts the observations that fall *in* that bucket.
    counts: Box<[AtomicU64]>,
    sum_bits: AtomicU64,
}

impl Histogram {
    pub fn new(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            counts: (0..=bounds.len()).map(|_| AtomicU64::new(0)).collect(),
            sum_bits: AtomicU64::new(0f64.to_bits()),
        }
    }

    pub fn observe(&self, value: f64) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        let slot = self.bounds.iter().position(|bound| value <= *bound).unwrap_or(self.bounds.len());
        self.counts[slot].fetch_add(1, Ordering::Relaxed);
        let mut current = self.sum_bits.load(Ordering::Relaxed);
        loop {
            let next = (f64::from_bits(current) + value).to_bits();
            match self.sum_bits.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(seen) => current = seen,
            }
        }
    }

    pub fn count(&self) -> u64 {
        self.counts.iter().map(|c| c.load(Ordering::Relaxed)).sum()
    }

    pub fn sum(&self) -> f64 {
        f64::from_bits(self.sum_bits.load(Ordering::Relaxed))
    }

    /// The sample lines (`_bucket`, `_sum`, `_count`) with an optional fixed label such as `endpoint="chat"`.
    pub fn render_samples(&self, name: &str, label: Option<(&str, &str)>, out: &mut String) {
        let prefix = label.map_or(String::new(), |(k, v)| format!("{k}=\"{v}\","));
        let mut cumulative = 0;
        for (index, bound) in self.bounds.iter().enumerate() {
            cumulative += self.counts[index].load(Ordering::Relaxed);
            let _ = writeln!(out, "{name}_bucket{{{prefix}le=\"{bound}\"}} {cumulative}");
        }
        cumulative += self.counts[self.bounds.len()].load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_bucket{{{prefix}le=\"+Inf\"}} {cumulative}");
        let tail = label.map_or(String::new(), |(k, v)| format!("{{{k}=\"{v}\"}}"));
        let _ = writeln!(out, "{name}_sum{tail} {}", self.sum());
        let _ = writeln!(out, "{name}_count{tail} {cumulative}");
    }

    /// `# HELP` and `# TYPE` followed by the samples of an unlabelled histogram.
    pub fn render(&self, name: &str, help: &str, out: &mut String) {
        header(name, help, "histogram", out);
        self.render_samples(name, None, out);
    }
}

pub fn header(name: &str, help: &str, kind: &str, out: &mut String) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
}

#[cfg(test)]
mod tests {
    use super::*;

    static BOUNDS: &[f64] = &[0.1, 1.0, 10.0];

    #[test]
    fn buckets_are_cumulative_and_sum_and_count_agree() {
        let h = Histogram::new(BOUNDS);
        for v in [0.05, 0.1, 0.5, 5.0, 50.0, f64::NAN, -1.0] {
            h.observe(v);
        }
        let mut text = String::new();
        h.render("t_seconds", "test", &mut text);
        assert!(text.contains("t_seconds_bucket{le=\"0.1\"} 2\n"), "{text}");
        assert!(text.contains("t_seconds_bucket{le=\"1\"} 3\n"), "{text}");
        assert!(text.contains("t_seconds_bucket{le=\"10\"} 4\n"), "{text}");
        assert!(text.contains("t_seconds_bucket{le=\"+Inf\"} 5\n"), "{text}");
        assert!(text.contains("t_seconds_count 5\n") && text.contains("t_seconds_sum 55.65\n"), "{text}");
        let mut labelled = String::new();
        h.render_samples("t_seconds", Some(("endpoint", "chat")), &mut labelled);
        assert!(labelled.contains("t_seconds_bucket{endpoint=\"chat\",le=\"+Inf\"} 5\n"), "{labelled}");
        assert!(labelled.contains("t_seconds_count{endpoint=\"chat\"} 5\n"), "{labelled}");
    }
}
