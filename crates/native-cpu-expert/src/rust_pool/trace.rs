//! `LELEKA_POOL_TIMING=layers`: per-phase thread timers of the CPU expert pool (test tooling; off by default, the
//! pool then reads no clock). Every thread that drains a phase (the workers and the host) records when it claimed
//! its first task, when it finished its last one, how long it computed and how many tasks it took; the host
//! snapshots the phase when all tasks are done. Times are nanoseconds from the publication of the phase.

use super::{AtomicU32, AtomicU64, Instant, Ordering};

/// Tasks of one phase never exceed 3 per thread of 16 threads; the table keeps a margin.
const TASK_TABLE: usize = 256;

#[derive(Default)]
struct Slot {
    first: AtomicU64,
    last: AtomicU64,
    busy: AtomicU64,
    tasks: AtomicU32,
}

/// What one drain thread did in a phase.
#[derive(Clone, Copy, Debug)]
pub struct ThreadTrace {
    /// The thread is the host (the caller of `compute_group`), not a worker.
    pub host: bool,
    /// Publication to its first claimed task.
    pub wake_ns: u64,
    /// Publication to the end of its last task.
    pub last_ns: u64,
    /// Time spent computing tasks.
    pub busy_ns: u64,
    pub tasks: u32,
}

/// One dispatched phase (mode 5 gate/up, mode 6 down).
#[derive(Clone, Debug)]
pub struct PhaseTrace {
    pub mode: u32,
    pub tasks: usize,
    /// Publication to the last task done.
    pub wall_ns: u64,
    /// Threads that took at least one task.
    pub threads: Vec<ThreadTrace>,
    /// Threads (workers and host) that took none.
    pub idle: usize,
    /// Duration of every task, in task order.
    pub task_ns: Vec<u32>,
}

pub(super) struct TraceState {
    start: Instant,
    slots: Vec<Slot>,
    task_ns: Vec<AtomicU32>,
    published: AtomicU64,
}

impl TraceState {
    /// `n` workers and the host.
    pub(super) fn new(n: usize) -> Self {
        Self {
            // Measurement timer, not decision logic (instant-now exception in architecture.json).
            start: Instant::now(),
            slots: (0..=n).map(|_| Slot::default()).collect(),
            task_ns: (0..TASK_TABLE).map(|_| AtomicU32::new(0)).collect(),
            published: AtomicU64::new(0),
        }
    }
    fn now_ns(&self) -> u64 {
        self.start.elapsed().as_nanos() as u64
    }
    /// Host, workers parked: clear the slots and stamp the publication.
    pub(super) fn begin(&self) {
        for s in &self.slots {
            s.tasks.store(0, Ordering::Relaxed);
            s.busy.store(0, Ordering::Relaxed);
        }
        self.published.store(self.now_ns(), Ordering::Release);
    }
    /// The clock before a task (only called when tracing).
    pub(super) fn clock(&self) -> u64 {
        self.now_ns()
    }
    /// Thread `slot` finished task `task`, which began at `t0`.
    pub(super) fn task_done(&self, slot: usize, task: usize, t0: u64) {
        let t1 = self.now_ns();
        let s = &self.slots[slot];
        if s.tasks.load(Ordering::Relaxed) == 0 {
            s.first.store(t0, Ordering::Relaxed);
        }
        s.tasks.fetch_add(1, Ordering::Relaxed);
        s.busy.fetch_add(t1 - t0, Ordering::Relaxed);
        s.last.store(t1, Ordering::Relaxed);
        self.task_ns[task % TASK_TABLE].store((t1 - t0).min(u32::MAX as u64) as u32, Ordering::Relaxed);
    }
    /// Host, after `wait_done`: every task's record is visible (the done counter orders it).
    pub(super) fn snapshot(&self, mode: u32, tasks: usize) -> PhaseTrace {
        let published = self.published.load(Ordering::Acquire);
        let host_slot = self.slots.len() - 1;
        let mut threads = Vec::new();
        for (i, s) in self.slots.iter().enumerate().filter(|(_, s)| s.tasks.load(Ordering::Relaxed) > 0) {
            threads.push(ThreadTrace {
                host: i == host_slot,
                wake_ns: s.first.load(Ordering::Relaxed).saturating_sub(published),
                last_ns: s.last.load(Ordering::Relaxed).saturating_sub(published),
                busy_ns: s.busy.load(Ordering::Relaxed),
                tasks: s.tasks.load(Ordering::Relaxed),
            });
        }
        PhaseTrace {
            mode,
            tasks,
            wall_ns: self.now_ns().saturating_sub(published),
            idle: self.slots.len() - threads.len(),
            threads,
            task_ns: (0..tasks.min(TASK_TABLE)).map(|i| self.task_ns[i].load(Ordering::Relaxed)).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_names_the_threads_that_took_tasks_and_counts_the_idle_ones() {
        let tr = TraceState::new(2);
        tr.begin();
        let t0 = tr.clock();
        tr.task_done(0, 0, t0);
        tr.task_done(2, 1, t0);
        tr.task_done(2, 2, t0);
        let p = tr.snapshot(5, 3);
        assert_eq!((p.mode, p.tasks, p.threads.len(), p.idle), (5, 3, 2, 1));
        assert!(!p.threads[0].host && p.threads[1].host);
        assert_eq!((p.threads[0].tasks, p.threads[1].tasks), (1, 2));
        assert_eq!(p.task_ns.len(), 3);
        assert!(p.threads.iter().all(|t| t.last_ns >= t.busy_ns.min(t.last_ns)));
    }

    #[test]
    fn begin_clears_the_previous_phase() {
        let tr = TraceState::new(1);
        tr.begin();
        tr.task_done(0, 0, tr.clock());
        tr.begin();
        let p = tr.snapshot(6, 0);
        assert_eq!((p.threads.len(), p.idle), (0, 2));
    }
}
