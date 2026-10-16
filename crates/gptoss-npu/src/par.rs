//! Small helpers for running a loop body on all cores with scoped threads.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Threads the helpers use; 0 means all cores.
static LIMIT: AtomicUsize = AtomicUsize::new(0);

/// Use at most `n` threads in this process from now on (0: all cores).
pub fn set_threads(n: usize) {
    LIMIT.store(n, Ordering::Relaxed);
}

pub fn threads() -> usize {
    let all = std::thread::available_parallelism().map_or(1, |n| n.get());
    match LIMIT.load(Ordering::Relaxed) {
        0 => all,
        n => n.min(all),
    }
}

/// Split `data` into chunks of `chunk` elements and run `f(chunk index, chunk)` over them on all cores.
pub fn for_chunks<T: Send>(data: &mut [T], chunk: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let chunk = chunk.max(1);
    let count = data.len().div_ceil(chunk);
    let workers = threads().min(count).max(1);
    if workers == 1 {
        for (i, c) in data.chunks_mut(chunk).enumerate() {
            f(i, c);
        }
        return;
    }
    let per = count.div_ceil(workers);
    std::thread::scope(|scope| {
        let f = &f;
        for (w, part) in data.chunks_mut(per * chunk).enumerate() {
            scope.spawn(move || {
                for (i, c) in part.chunks_mut(chunk).enumerate() {
                    f(w * per + i, c);
                }
            });
        }
    });
}

/// Run `f(item, worker state)` for `items` work items claimed dynamically by all cores; each worker owns a
/// state made by `init`, and the states come back for the caller to combine.
pub fn dynamic<S: Send>(
    items: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(usize, &mut S) + Sync,
) -> Vec<S> {
    let next = AtomicUsize::new(0);
    let workers = threads().min(items).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut state = init();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= items {
                            break;
                        }
                        f(i, &mut state);
                    }
                    state
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("worker panicked"))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_are_visited_once_with_their_index() {
        let mut data = vec![0usize; 1000];
        for_chunks(&mut data, 7, |i, c| {
            for v in c.iter_mut() {
                *v += i + 1;
            }
        });
        for (j, v) in data.iter().enumerate() {
            assert_eq!(*v, j / 7 + 1);
        }
    }

    #[test]
    fn dynamic_items_are_claimed_exactly_once() {
        let states = dynamic(500, Vec::new, |i, s: &mut Vec<usize>| s.push(i));
        let mut all: Vec<usize> = states.into_iter().flatten().collect();
        all.sort_unstable();
        assert_eq!(all, (0..500).collect::<Vec<_>>());
    }
}
