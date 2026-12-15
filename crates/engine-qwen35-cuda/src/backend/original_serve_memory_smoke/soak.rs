//! The soak scenario: mixed requests (cancels, refusals, long prompts, prefix-cache churn) judged flat after warm-up.
use super::traffic::{Tally, TrafficRequest};
use super::{Census, Mem, Tolerances, check_flat, list, number, print_report};

/// The knobs of the soak.
struct Soak {
    requests: usize,
    big: Vec<usize>,
    big_every: usize,
    sessions_n: usize,
    warmup: usize,
}
impl Soak {
    fn from_env() -> Soak {
        Soak {
            requests: number("LELEKA_MEM_REQUESTS", 220),
            big: list("LELEKA_MEM_BIG", "100000,180000"),
            big_every: number("LELEKA_MEM_BIG_EVERY", 55),
            sessions_n: number("LELEKA_MEM_SESSIONS", 6),
            warmup: number("LELEKA_MEM_WARMUP", 30),
        }
    }
    fn kind(&self, i: usize) -> &'static str {
        if i > 0 && i.rem_euclid(self.big_every) == 0 {
            "big"
        } else if i % 11 == 7 {
            "overlong"
        } else if i % 7 == 3 {
            "cancel"
        } else {
            "normal"
        }
    }
}
impl Mem<'_, '_> {
    pub(super) fn soak(&mut self) {
        let plan = Soak::from_env();
        let mut sessions = self.sessions(plan.sessions_n);
        let mut series: Vec<Census> = Vec::new();
        let mut tally = Tally::default();
        let started = std::time::Instant::now();
        for i in 0..plan.requests {
            let s = (self.rng.next() as usize) % plan.sessions_n;
            let kind = plan.kind(i);
            self.soak_request(&plan, TrafficRequest { kind, request_index: i }, &mut sessions[s], &mut tally);
            if self.stack.health().is_some() {
                self.failed.push(format!("stack lost an owner at request {i}"));
                break;
            }
            self.guard("soak");
            if i % 5 == 4 || kind == "big" {
                self.governor.sample_now();
                series.push(self.census());
            }
            if i % 20 == 19 {
                self.print_progress(i, &tally, &series, started);
            }
        }
        self.soak_result(&plan, &series, &tally);
    }
    fn soak_request(&mut self, plan: &Soak, turn: TrafficRequest<'_>, session: &mut Vec<u32>, t: &mut Tally) {
        let TrafficRequest { kind, request_index: i } = turn;
        match kind {
            "overlong" => self.overlong(i, &mut t.refused, true),
            "big" => {
                let target = plan.big[t.bigs % plan.big.len()];
                t.bigs += 1;
                self.big(i, target, &mut t.served);
            }
            _ => {
                let cap = 60_000.min(self.max_context.saturating_sub(6000));
                self.session_turn(turn, session, cap, t);
            }
        }
    }
    fn print_progress(&self, i: usize, t: &Tally, series: &[Census], started: std::time::Instant) {
        eprintln!(
            "MEM-SOAK i={} served={} cancelled={} refused={} big={} elapsed_s={:.0} census={} prefix={}",
            i + 1,
            t.served,
            t.cancelled,
            t.refused,
            t.bigs,
            started.elapsed().as_secs_f64(),
            serde_json::to_string(series.last().unwrap()).unwrap(),
            self.stack.prefix_metrics().unwrap_or_default()
        );
    }
    fn soak_result(&mut self, plan: &Soak, series: &[Census], t: &Tally) {
        // the big prompts are not warm-up noise but they are rare: judge from the first quarter after warm-up
        let tolerances = Tolerances { rss: 512 << 20, ..Tolerances::default() };
        let flat = check_flat(series, plan.warmup / 5, &tolerances);
        eprintln!(
            "MEM-SOAK-RESULT served={} cancelled={} refused={} big={}\n{flat}",
            t.served, t.cancelled, t.refused, t.bigs
        );
        eprintln!("MEM-SOAK-SERIES {}", serde_json::to_string(series).unwrap());
        print_report(&self.memory, "soak-end");
        if !flat.ok {
            self.failed.push("process memory not flat after warm-up".into());
        }
    }
}
