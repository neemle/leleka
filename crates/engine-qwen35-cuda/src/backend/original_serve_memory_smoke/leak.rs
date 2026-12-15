//! The leak scenario: a time-bounded mixed workload for the RSS-slope question. Every `LELEKA_MEM_LEAK_SAMPLE_S`
//! seconds it samples RSS split into anon / file / shmem, swap, meminfo (Cached, Shmem, file LRU), VRAM, the
//! prefix store and the glibc heap, then fits the slope of each series against the request count after the
//! warm-up and prints it with its confidence interval.
use super::traffic::{Tally, TrafficRequest};
use super::{Census, Mem, PathBuf, env, list, number, print_report};

const TSV_HEADER: &str = "t_s\treq\trss\trss_anon\trss_file\trss_shmem\tswap\tavail\tcached\tshmem_sys\t\
    active_file\tinactive_file\tvram_used\tvram_acct\tprefix_store\tmalloc_arena\tmalloc_in_use\tmalloc_free\t\
    malloc_mmapped\tthreads\tfds\n";
/// The names of the series of a sample after the request count.
const SERIES: [&str; 11] = [
    "rss",
    "rss_anon",
    "rss_file",
    "rss_shmem",
    "swap",
    "vram_used",
    "vram_accounted",
    "prefix_store",
    "malloc_in_use",
    "malloc_free",
    "mem_available",
];

/// The knobs of the leak run.
struct Leak {
    seconds: u64,
    sample_every: u64,
    warm_frac: f64,
    sessions_n: usize,
    session_cap: usize,
    big: Vec<usize>,
    big_every: usize,
    tsv_path: Option<PathBuf>,
}
impl Leak {
    fn from_env(max_context: usize) -> Leak {
        Leak {
            seconds: number("LELEKA_MEM_LEAK_SECS", 10_800) as u64,
            sample_every: number("LELEKA_MEM_LEAK_SAMPLE_S", 30) as u64,
            warm_frac: number("LELEKA_MEM_LEAK_WARMUP_PCT", 25) as f64 / 100.0,
            sessions_n: number("LELEKA_MEM_SESSIONS", 8),
            session_cap: number("LELEKA_MEM_SESSION_CAP", 40_000).min(max_context.saturating_sub(6000)),
            big: list("LELEKA_MEM_BIG", "100000,180000"),
            big_every: number("LELEKA_MEM_BIG_EVERY", 120),
            tsv_path: env::var_os("LELEKA_MEM_LEAK_TSV").map(PathBuf::from),
        }
    }
    fn kind(&self, req: usize, roll: u64) -> &'static str {
        if req > 0 && req.rem_euclid(self.big_every) == 0 {
            "big"
        } else if roll < 4 {
            "overlong"
        } else if roll < 12 {
            "cancel"
        } else if roll < 18 {
            "fresh"
        } else {
            "normal"
        }
    }
}
/// The state of a leak run: the requests so far, the samples and the TSV of them.
struct Run {
    tsv: String,
    next_sample: u64,
    tally: Tally,
    req: usize,
    /// req, rss, anon, file, shmem, swap, vram, vram_acct, prefix, malloc_in_use, malloc_free, avail
    series: Vec<[f64; 12]>,
}
impl Mem<'_, '_> {
    pub(super) fn leak(&mut self) {
        let plan = Leak::from_env(self.max_context);
        let mut sessions = self.sessions(plan.sessions_n);
        let mut run =
            Run { tsv: String::from(TSV_HEADER), next_sample: 0, tally: Tally::default(), req: 0, series: Vec::new() };
        let started = std::time::Instant::now();
        while started.elapsed().as_secs() < plan.seconds {
            let s = (self.rng.next() as usize) % plan.sessions_n;
            let roll = self.rng.next() % 100;
            self.leak_request(&plan, plan.kind(run.req, roll), &mut sessions[s], &mut run);
            run.req += 1;
            if self.stack.health().is_some() {
                self.failed.push(format!("stack lost an owner at request {}", run.req));
                break;
            }
            self.guard("leak soak");
            let t = started.elapsed().as_secs();
            if t >= run.next_sample {
                run.next_sample = t + plan.sample_every;
                self.leak_sample(t, &plan, &mut run);
            }
        }
        if let Some(path) = &plan.tsv_path {
            let _ = std::fs::write(path, &run.tsv);
        }
        leak_fit(&run, plan.warm_frac);
        print_report(&self.memory, "leak-end");
    }
    fn leak_request(&mut self, plan: &Leak, kind: &str, session: &mut Vec<u32>, run: &mut Run) {
        let (req, t) = (run.req, &mut run.tally);
        match kind {
            "overlong" => self.overlong(req, &mut t.refused, false),
            "big" => {
                let target = plan.big[t.bigs % plan.big.len()].min(self.max_context.saturating_sub(64));
                t.bigs += 1;
                self.big(req, target, &mut t.served);
            }
            "fresh" => {
                // an unshared session: its own task text, 8k..30k tokens, never seen again
                t.fresh += 1;
                self.fresh(req, &mut t.served);
            }
            _ => self.session_turn(TrafficRequest { kind, request_index: req }, session, plan.session_cap, t),
        }
    }
    /// One sample: the TSV row, the series point and the `MEM-LEAK` line.
    fn leak_sample(&mut self, t: u64, plan: &Leak, run: &mut Run) {
        self.governor.sample_now();
        let c = self.census();
        let facts = self.governor.probe();
        let heap = leleka_memory_os::heap::stats().unwrap_or_default();
        let prefix = self.stack.prefix_bytes() as u64;
        let row = tsv_row(t, run.req, &c, (&facts, &heap), prefix);
        run.tsv.push_str(&row.map(|v| v.to_string()).join("\t"));
        run.tsv.push('\n');
        run.series.push(series_point(run.req, &c, &heap, prefix));
        print_leak_line(t, run, &row);
        if let Some(path) = &plan.tsv_path {
            let _ = std::fs::write(path, &run.tsv);
        }
    }
}
/// The numbers of the TSV row, in the order of `TSV_HEADER`.
fn tsv_row(
    t: u64,
    req: usize,
    c: &Census,
    (facts, heap): (&leleka_memory::HostFacts, &leleka_memory_os::heap::HeapStats),
    prefix: u64,
) -> [u64; 21] {
    let mi = &facts.meminfo;
    let host = [t, req as u64, c.rss, c.rss_anon, c.rss_file, c.rss_shmem, c.swap, c.available];
    let meminfo =
        [mi.cached.unwrap_or(0), mi.shmem.unwrap_or(0), mi.active_file.unwrap_or(0), mi.inactive_file.unwrap_or(0)];
    let device = [c.device_used.unwrap_or(0), c.device_accounted.unwrap_or(0), prefix];
    let process = [heap.arena, heap.in_use, heap.free, heap.mmapped, c.threads, c.fds];
    let mut row = [0u64; 21];
    for (slot, value) in row.iter_mut().zip(host.into_iter().chain(meminfo).chain(device).chain(process)) {
        *slot = value;
    }
    row
}
/// The point of the series: the request count and the values the slopes are fitted to.
fn series_point(req: usize, c: &Census, heap: &leleka_memory_os::heap::HeapStats, prefix: u64) -> [f64; 12] {
    [
        req as f64,
        c.rss as f64,
        c.rss_anon as f64,
        c.rss_file as f64,
        c.rss_shmem as f64,
        c.swap as f64,
        c.device_used.unwrap_or(0) as f64,
        c.device_accounted.unwrap_or(0) as f64,
        prefix as f64,
        heap.in_use as f64,
        heap.free as f64,
        c.available as f64,
    ]
}
/// The `MEM-LEAK` line of a sample, in MiB.
fn print_leak_line(t: u64, run: &Run, row: &[u64; 21]) {
    let mib = |index: usize| row[index] >> 20;
    let tally = &run.tally;
    eprintln!(
        "MEM-LEAK t={t} req={} served={} cancelled={} refused={} fresh={} big={} rss={} anon={} file={} shmem={} \
         swap={} avail={} vram={} prefix={} malloc_in_use={} malloc_free={} malloc_arena={} mmapped={} threads={} \
         fds={}",
        run.req,
        tally.served,
        tally.cancelled,
        tally.refused,
        tally.fresh,
        tally.bigs,
        mib(2),
        mib(3),
        mib(4),
        mib(5),
        mib(6),
        mib(7),
        mib(12),
        mib(14),
        mib(16),
        mib(17),
        mib(15),
        mib(18),
        row[19],
        row[20]
    );
}
/// The slope after the warm-up, in MiB per 1000 requests, for every series.
fn leak_fit(run: &Run, warm_frac: f64) {
    let series = &run.series;
    let skip = (series.len() as f64 * warm_frac) as usize;
    let tail = &series[skip.min(series.len())..];
    eprintln!(
        "MEM-LEAK-FIT requests={} samples={} used_for_fit={} (after {:.0}% warm-up); slope in MiB per 1000 requests \
         with its 95% interval (OLS) and the Theil-Sen slope",
        run.req,
        series.len(),
        tail.len(),
        warm_frac * 100.0
    );
    for (k, name) in SERIES.iter().enumerate() {
        let pts: Vec<(f64, f64)> = tail.iter().map(|r| (r[0], r[k + 1])).collect();
        match leleka_memory::census::fit_slope(&pts) {
            Some(f) => print_fit(name, &f, &pts),
            None => eprintln!("MEM-LEAK-FIT {name}: too few samples"),
        }
    }
    let t = &run.tally;
    eprintln!(
        "MEM-LEAK-RESULT requests={} served={} cancelled={} refused={} fresh={} big={}",
        run.req, t.served, t.cancelled, t.refused, t.fresh, t.bigs
    );
}
fn print_fit(name: &str, f: &leleka_memory::census::SlopeFit, pts: &[(f64, f64)]) {
    const MIB: f64 = 1_048_576.0;
    eprintln!(
        "MEM-LEAK-FIT {name:<15} slope {:+9.3} MiB/1000req  [{:+9.3}, {:+9.3}]  theil-sen {:+9.3}  r2 {:.3}  n={}  \
         first {:.0} MiB last {:.0} MiB{}",
        f.slope * 1000.0 / MIB,
        f.ci95_low * 1000.0 / MIB,
        f.ci95_high * 1000.0 / MIB,
        f.theil_sen * 1000.0 / MIB,
        f.r2,
        f.n,
        pts.first().map_or(0.0, |p| p.1) / MIB,
        pts.last().map_or(0.0, |p| p.1) / MIB,
        if f.includes_zero() { "  (zero inside)" } else { "" }
    );
}
