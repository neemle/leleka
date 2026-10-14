//! A small persistent thread pool (no `unsafe`).
//!
//! Spawning OS threads for every matrix-vector product costs more than the product itself once there
//! are many threads (measured: 257 ms per token with 5 threads and 538 ms with 12, against about 125 ms
//! of memory traffic). The pool keeps `n - 1` workers parked on channels; `broadcast` runs one closure on
//! every participant (the workers and the calling thread) and collects one result each. Work is shared
//! dynamically by the closure itself (an atomic chunk counter), which suits a CPU with fast and slow
//! cores. All data the closure touches is owned or `Arc`-shared, which is what `'static` requires.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

type Job = Box<dyn FnOnce() + Send + 'static>;

pub struct Pool {
    workers: Vec<Sender<Job>>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    /// A pool with `threads` participants in total: `threads - 1` workers plus the caller.
    pub fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let mut workers = Vec::new();
        let mut handles = Vec::new();
        for i in 1..threads {
            let (tx, rx): (Sender<Job>, Receiver<Job>) = channel();
            workers.push(tx);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("leleka-pool-{i}"))
                    .spawn(move || {
                        while let Ok(job) = rx.recv() {
                            job();
                        }
                    })
                    .expect("spawn pool worker"),
            );
        }
        Self { workers, handles }
    }

    /// Number of participants, including the calling thread.
    pub fn participants(&self) -> usize {
        self.workers.len() + 1
    }

    /// Run `f(participant_index)` on every participant and return the results in index order.
    /// Index 0 runs on the calling thread.
    pub fn broadcast<R, F>(&self, f: F) -> Vec<R>
    where
        R: Send + 'static,
        F: Fn(usize) -> R + Send + Sync + 'static,
    {
        let f = Arc::new(f);
        let (tx, rx) = channel::<(usize, R)>();
        for (i, worker) in self.workers.iter().enumerate() {
            let (f, tx) = (f.clone(), tx.clone());
            let index = i + 1;
            worker
                .send(Box::new(move || {
                    let r = f(index);
                    let _ = tx.send((index, r));
                }))
                .expect("pool worker is alive");
        }
        drop(tx);
        let mut results: Vec<Option<R>> = (0..self.participants()).map(|_| None).collect();
        results[0] = Some(f(0));
        for _ in 0..self.workers.len() {
            let (index, r) = rx.recv().expect("a pool worker panicked");
            results[index] = Some(r);
        }
        results
            .into_iter()
            .map(|r| r.expect("every participant answered"))
            .collect()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.workers.clear(); // closing the channels ends the worker loops
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Shared counter handing out chunk indices `0..total` exactly once across participants.
pub struct ChunkCounter {
    next: std::sync::atomic::AtomicUsize,
    total: usize,
}

impl ChunkCounter {
    pub fn new(total: usize) -> Arc<Self> {
        Arc::new(Self {
            next: std::sync::atomic::AtomicUsize::new(0),
            total,
        })
    }

    pub fn claim(&self) -> Option<usize> {
        let i = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        (i < self.total).then_some(i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadcast_runs_once_per_participant_in_index_order() {
        for threads in [1usize, 2, 5] {
            let pool = Pool::new(threads);
            assert_eq!(pool.participants(), threads);
            let results = pool.broadcast(|i| i * 10);
            assert_eq!(results, (0..threads).map(|i| i * 10).collect::<Vec<_>>());
        }
    }

    #[test]
    fn chunks_are_claimed_exactly_once_across_participants() {
        let pool = Pool::new(4);
        let counter = ChunkCounter::new(10_000);
        let c = counter.clone();
        let claimed: Vec<Vec<usize>> = pool.broadcast(move |_| {
            let mut mine = Vec::new();
            while let Some(i) = c.claim() {
                mine.push(i);
            }
            mine
        });
        let mut all: Vec<usize> = claimed.into_iter().flatten().collect();
        all.sort_unstable();
        assert_eq!(all, (0..10_000).collect::<Vec<_>>());
    }

    #[test]
    fn the_pool_is_reusable_and_shuts_down_cleanly() {
        let pool = Pool::new(3);
        for round in 0..200usize {
            let sum: usize = pool.broadcast(move |i| i + round).into_iter().sum();
            assert_eq!(sum, 3 * round + 3);
        }
        drop(pool);
    }
}
