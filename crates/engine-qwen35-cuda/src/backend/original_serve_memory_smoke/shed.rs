//! The shed scenario: the prefix cache evicted, requests refused and the budget restored, driven by floors moved
//! next to the memory the host has now, so the real limit is never approached.
use super::{Admission, Level, Mem, RequestShape, number, print_report};
use std::time::Duration;

impl Mem<'_, '_> {
    fn available(&self) -> u64 {
        crate::conversation::memory::available_memory(&self.memory).unwrap_or(0)
    }
    fn shape(&self, n: usize) -> RequestShape {
        RequestShape { prompt_tokens: n as u64, max_new_tokens: 8, max_context: self.max_context as u64 }
    }
    pub(super) fn shed(&mut self) {
        let ballast_mib = self.shed_floors();
        self.shed_grow();
        let prompt = self.shed_evict();
        let ballast = self.shed_ballast(ballast_mib);
        self.shed_reject(&prompt);
        // 3. the pressure is over: three calm samples per step, budget restored, requests served and the cache refills
        drop(ballast);
        self.shed_recover(&prompt);
    }
    /// Moves the floors next to the memory the host has now; the real limits are never approached. Returns the
    /// ballast to push the host with.
    fn shed_floors(&self) -> usize {
        let a0 = crate::conversation::memory::available_memory(&self.memory).expect("MemAvailable unknown");
        let soft_below = (number("LELEKA_MEM_SOFT_BELOW_MIB", 1536) as u64) << 20;
        let hard_below = (number("LELEKA_MEM_HARD_BELOW_MIB", 3072) as u64) << 20;
        let ballast_mib = number("LELEKA_MEM_BALLAST_MIB", 3584);
        assert!(a0 >= self.abort_gib << 30, "start with more than the guard");
        self.governor.set_floors(a0 - soft_below, a0 - hard_below).expect("floors");
        eprintln!(
            "MEM-SHED start available_mib={} soft_mib={} hard_mib={}",
            a0 >> 20,
            (a0 - soft_below) >> 20,
            (a0 - hard_below) >> 20
        );
        ballast_mib
    }
    /// 1. grow the prefix cache until the soft floor is crossed (or the budget is full)
    fn shed_grow(&mut self) {
        let mut max_used = 0usize;
        let mut shed_seen = false;
        for i in 0..number("LELEKA_MEM_FILL_MAX", 60) {
            let Some((used, level)) = self.grow_once(i) else { break };
            max_used = max_used.max(used);
            if level != Level::Normal {
                shed_seen = true;
                break;
            }
        }
        if !shed_seen {
            eprintln!(
                "MEM-SHED the prefix cache reached its budget ({} MiB) without crossing the soft floor",
                max_used >> 20
            );
            self.failed.push("shed level never reached by cache growth".into());
        }
    }
    /// One more session in the prefix cache; its bytes in use and the level afterwards, or None when the
    /// request failed.
    fn grow_once(&mut self, i: usize) -> Option<(usize, Level)> {
        let prompt = self.prompt(&format!("<|im_start|>user\nShed {i}.\n"), (i % 2) as u8, 20_000);
        if let Err(e) = self.serve(&prompt, 4, None, None) {
            self.failed.push(format!("grow {i}: {e:?}"));
            return None;
        }
        self.governor.sample_now();
        let used = self.stack.prefix_bytes();
        let level = self.governor.level();
        eprintln!(
            "MEM-SHED grow i={i} level={} prefix_used_mib={} available_mib={}",
            level.as_str(),
            used >> 20,
            self.available() >> 20
        );
        self.guard("growing the prefix cache");
        Some((used, level))
    }
    /// The next request applies the directive: the cache evicts before it starts. Returns that prompt.
    fn shed_evict(&mut self) -> Vec<u32> {
        let prompt = self.prompt("<|im_start|>user\nafter shed\n", 0, 3000);
        if self.governor.admit(&self.shape(prompt.len())) != Admission::Admit {
            self.failed.push("shedding must still admit requests".into());
        }
        let used_before = self.stack.prefix_bytes();
        let (avail_before, rss_before) = (self.available(), self.census().rss);
        let _ = self.serve(&prompt, 4, None, None);
        let used_after = self.stack.prefix_bytes();
        let (avail_after, rss_after) = (self.available(), self.census().rss);
        eprintln!(
            "MEM-SHED evicted: prefix {} MiB -> {} MiB (level {}); MemAvailable {} -> {} MiB, RSS {} -> {} MiB",
            used_before >> 20,
            used_after >> 20,
            self.governor.level().as_str(),
            avail_before >> 20,
            avail_after >> 20,
            rss_before >> 20,
            rss_after >> 20
        );
        if used_after >= used_before && used_before > 0 {
            self.failed.push("the prefix cache did not shrink under shed".into());
        }
        prompt
    }
    /// 2. ballast pushes the host below the hard floor
    fn shed_ballast(&self, ballast_mib: usize) -> Vec<u8> {
        let mut ballast: Vec<u8> = Vec::new();
        let step = 256usize << 20;
        while ballast.len() < ballast_mib << 20 && self.governor.level() != Level::Reject {
            let at = ballast.len();
            ballast.resize(at + step, 1);
            // touch every page so the allocation is resident
            for i in (at..ballast.len()).step_by(4096) {
                ballast[i] = (i >> 12) as u8;
            }
            self.governor.sample_now();
            self.guard("ballast");
        }
        eprintln!(
            "MEM-SHED ballast {} MiB level={} available_mib={}",
            ballast.len() >> 20,
            self.governor.level().as_str(),
            self.available() >> 20
        );
        ballast
    }
    /// Requests are refused and everything is shed.
    fn shed_reject(&mut self, prompt: &[u32]) {
        match self.governor.admit(&self.shape(prompt.len())) {
            Admission::Refuse(r) if r.status == 503 && r.code == "memory_pressure" => {
                eprintln!("MEM-SHED refused: {} retry_after={}s", r.message, r.retry_after_secs)
            }
            other => self.failed.push(format!("no 503 at the hard floor: {other:?}")),
        }
        let _ = self.serve(prompt, 4, None, None);
        if self.stack.prefix_bytes() != 0 {
            self.failed.push(format!("the prefix cache still holds {} MiB at reject", self.stack.prefix_bytes() >> 20));
        }
        print_report(&self.memory, "reject");
    }
    /// The baseline drifted while the test ran (mapped expert pages warmed up): re-centre the floors on what the
    /// host has now, so the hysteresis margin (1 GiB above the soft floor) can be met; the recovery path itself is
    /// what is under test.
    fn recenter_floors(&self) {
        std::thread::sleep(Duration::from_millis(500));
        let a_now = crate::conversation::memory::available_memory(&self.memory).expect("MemAvailable unknown");
        self.governor.set_floors(a_now - (2048u64 << 20), a_now - (3584u64 << 20)).expect("floors");
    }
    fn shed_recover(&mut self, prompt: &[u32]) {
        self.recenter_floors();
        for i in 0..14 {
            std::thread::sleep(Duration::from_millis(300));
            self.governor.sample_now();
            if self.governor.level() == Level::Normal {
                eprintln!("MEM-SHED recovered after {} samples", i + 1);
                break;
            }
        }
        if self.governor.level() != Level::Normal {
            let level = self.governor.level().as_str();
            self.failed.push(format!("level stayed {level} after the ballast was freed"));
        }
        if self.governor.admit(&self.shape(prompt.len())) != Admission::Admit {
            self.failed.push("requests are not admitted again after recovery".into());
        }
        let r = self.serve(prompt, 4, None, None);
        let restored = self.stack.prefix_budget_bytes();
        eprintln!(
            "MEM-SHED after recovery: served={} prefix_budget_mib={} prefix_used_mib={}",
            r.is_ok(),
            restored >> 20,
            self.stack.prefix_bytes() >> 20
        );
        if r.is_err() || restored < (1 << 30) {
            self.failed.push("the prefix budget was not restored".into());
        }
        print_report(&self.memory, "recovered");
    }
}
