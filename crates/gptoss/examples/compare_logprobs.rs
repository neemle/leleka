//! Compare two teacher-forced log-probability dumps (see `dump_logprobs`): ours and a reference.
//!
//! Run: `cargo run --release -p leleka-gptoss --example compare_logprobs -- <ours.jsonl> <reference.jsonl>
//! [skip_first]`
//! Reports, over the positions that both files describe: how often the best token agrees, the
//! log-probability differences of tokens present in both top lists, a KL divergence restricted to the
//! shared top tokens, and the mean negative log-likelihood of the actual next token under each side
//! (positions where it is outside either top list are counted separately).

use std::collections::HashMap;

struct Position {
    next: Option<u32>,
    top: Vec<(u32, f64)>,
}

fn parse(path: &str) -> Vec<Position> {
    std::fs::read_to_string(path)
        .expect("read file")
        .lines()
        .map(|line| {
            let next = line
                .split("\"next\":")
                .nth(1)
                .and_then(|r| r.split(',').next())
                .and_then(|n| n.parse().ok());
            let top_part = line.split("\"top\":[").nth(1).expect("top list");
            let top = top_part
                .split("],[")
                .map(|pair| {
                    let pair = pair.trim_matches(|c| c == '[' || c == ']' || c == '}');
                    let (id, lp) = pair.split_once(',').expect("pair");
                    (id.parse().expect("id"), lp.parse().expect("logprob"))
                })
                .collect();
            Position { next, top }
        })
        .collect()
}

/// Position bins: [lo, hi) boundaries.
const BINS: [usize; 7] = [0, 10, 30, 60, 100, 200, usize::MAX];

/// Per position bin: positions, best-token log-probability difference, KL, agreements.
type BinStat = (usize, f64, f64, usize);

/// What the comparison accumulates over the positions.
struct Stats {
    agree: usize,
    count: usize,
    d_top_sum: f64,
    d_top_max: f64,
    d_shared_sum: f64,
    d_shared_n: usize,
    d_shared_max: f64,
    kl_sum: f64,
    kl_max: f64,
    nll_ours: f64,
    nll_ref: f64,
    nll_n: usize,
    nll_missing: usize,
    worst: Vec<(f64, usize)>,
    bin_stats: Vec<BinStat>,
}

impl Stats {
    fn new() -> Self {
        Self {
            agree: 0,
            count: 0,
            d_top_sum: 0.0,
            d_top_max: 0.0,
            d_shared_sum: 0.0,
            d_shared_n: 0,
            d_shared_max: 0.0,
            kl_sum: 0.0,
            kl_max: 0.0,
            nll_ours: 0.0,
            nll_ref: 0.0,
            nll_n: 0,
            nll_missing: 0,
            worst: Vec::new(),
            bin_stats: vec![(0, 0.0, 0.0, 0); BINS.len() - 1],
        }
    }

    /// Account for position `i`, which both sides describe.
    fn add(&mut self, i: usize, a: &Position, b: &Position) {
        self.count += 1;
        let agrees = a.top[0].0 == b.top[0].0;
        self.agree += usize::from(agrees);
        let d = (a.top[0].1 - b.top[0].1).abs();
        self.d_top_sum += d;
        self.d_top_max = self.d_top_max.max(d);
        self.worst.push((d, i));
        let ours_map: HashMap<u32, f64> = a.top.iter().copied().collect();
        let ref_map: HashMap<u32, f64> = b.top.iter().copied().collect();
        let kl = self.add_shared(&ours_map, &ref_map);
        let bin = BINS.windows(2).position(|w| i >= w[0] && i < w[1]).expect("bin");
        let stat = &mut self.bin_stats[bin];
        stat.0 += 1;
        stat.1 += d;
        stat.2 += kl;
        stat.3 += usize::from(agrees);
        if let Some(next) = a.next {
            self.add_next(ours_map.get(&next), ref_map.get(&next));
        }
    }

    /// The restricted distributions over the tokens both sides list: their differences and the KL divergence.
    fn add_shared(&mut self, ours_map: &HashMap<u32, f64>, ref_map: &HashMap<u32, f64>) -> f64 {
        let shared: Vec<u32> = ours_map.keys().filter(|k| ref_map.contains_key(k)).copied().collect();
        for k in &shared {
            let d = (ours_map[k] - ref_map[k]).abs();
            self.d_shared_sum += d;
            self.d_shared_n += 1;
            self.d_shared_max = self.d_shared_max.max(d);
        }
        let zo: f64 = shared.iter().map(|k| ours_map[k].exp()).sum();
        let zr: f64 = shared.iter().map(|k| ref_map[k].exp()).sum();
        let kl: f64 = shared
            .iter()
            .map(|k| {
                let p = ref_map[k].exp() / zr;
                let q = ours_map[k].exp() / zo;
                p * (p / q).ln()
            })
            .sum();
        self.kl_sum += kl;
        self.kl_max = self.kl_max.max(kl);
        kl
    }

    /// The log-probability of the actual next token under each side (when both list it).
    fn add_next(&mut self, ours: Option<&f64>, reference: Option<&f64>) {
        match (ours, reference) {
            (Some(x), Some(y)) => {
                self.nll_ours -= x;
                self.nll_ref -= y;
                self.nll_n += 1;
            }
            _ => self.nll_missing += 1,
        }
    }

    fn report(&mut self) {
        let c = self.count as f64;
        println!(
            "best token agrees at {}/{} positions ({:.1}%)",
            self.agree,
            self.count,
            100.0 * self.agree as f64 / c
        );
        println!(
            "|difference| of the best token's log-probability: mean {:.4}, max {:.4}",
            self.d_top_sum / c,
            self.d_top_max
        );
        println!(
            "|difference| over all shared top-20 tokens: mean {:.4}, max {:.4} ({} values)",
            self.d_shared_sum / self.d_shared_n.max(1) as f64,
            self.d_shared_max,
            self.d_shared_n
        );
        println!(
            "KL(reference || ours) on shared top tokens: mean {:.5}, max {:.5}",
            self.kl_sum / c,
            self.kl_max
        );
        self.report_nll();
        self.report_bins();
        self.report_worst();
    }

    fn report_nll(&self) {
        let (n, missing) = (self.nll_n, self.nll_missing);
        if n > 0 {
            println!(
                "mean NLL of the actual next token over {n} positions: ours {:.4}, reference {:.4} \
                 (difference {:+.4}); \
                 {missing} positions had it outside a top list",
                self.nll_ours / n as f64,
                self.nll_ref / n as f64,
                (self.nll_ours - self.nll_ref) / n as f64
            );
        }
    }

    fn report_bins(&self) {
        println!("by position (count, mean |d top|, mean KL, best-token agreement):");
        for (w, s) in BINS.windows(2).zip(&self.bin_stats) {
            if s.0 > 0 {
                let hi = if w[1] == usize::MAX {
                    "end".to_owned()
                } else {
                    (w[1] - 1).to_string()
                };
                println!(
                    "  {:>3}..{:<4} n={:<4} {:.4}  {:.5}  {:.0}%",
                    w[0],
                    hi,
                    s.0,
                    s.1 / s.0 as f64,
                    s.2 / s.0 as f64,
                    100.0 * s.3 as f64 / s.0 as f64
                );
            }
        }
    }

    fn report_worst(&mut self) {
        self.worst.sort_by(|a, b| b.0.total_cmp(&a.0));
        let list: Vec<String> = self
            .worst
            .iter()
            .take(5)
            .map(|(d, i)| format!("pos {i}: {d:.3}"))
            .collect();
        println!("largest best-token differences: {}", list.join(", "));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: compare_logprobs <ours.jsonl> <reference.jsonl> [skip_first]");
        std::process::exit(2);
    }
    let skip: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let (ours, reference) = (parse(&args[0]), parse(&args[1]));
    let n = ours.len().min(reference.len());
    println!(
        "positions: ours {}, reference {}, compared {}",
        ours.len(),
        reference.len(),
        n - skip
    );
    let mut stats = Stats::new();
    for i in skip..n {
        stats.add(i, &ours[i], &reference[i]);
    }
    stats.report();
}
