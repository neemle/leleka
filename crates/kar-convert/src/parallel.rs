//! Splitting work over the processor's cores.

pub fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Calls `work(index, out_chunk, input_chunk)` for every pair of chunks, several chunks per thread.
pub fn zip_chunks<I: Sync, O: Send>(
    (input, input_chunk): (&[I], usize),
    (out, out_chunk): (&mut [O], usize),
    work: impl Fn(usize, &[I], &mut [O]) + Sync,
) {
    let pairs = input.len().div_ceil(input_chunk);
    let per_thread = pairs.div_ceil(threads()).max(1);
    std::thread::scope(|scope| {
        let parts = input.chunks(per_thread * input_chunk).zip(out.chunks_mut(per_thread * out_chunk));
        for (part, (input, out)) in parts.enumerate() {
            let work = &work;
            scope.spawn(move || {
                for (n, (input, out)) in input.chunks(input_chunk).zip(out.chunks_mut(out_chunk)).enumerate() {
                    work(part * per_thread + n, input, out);
                }
            });
        }
    });
}

/// `work(i)` for every `i` below `count`, the results in order.
pub fn map<T: Send>(count: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let per_thread = count.div_ceil(threads()).max(1);
    std::thread::scope(|scope| {
        for (part, chunk) in out.chunks_mut(per_thread).enumerate() {
            let work = &work;
            scope.spawn(move || {
                for (n, slot) in chunk.iter_mut().enumerate() {
                    *slot = Some(work(part * per_thread + n));
                }
            });
        }
    });
    out.into_iter().flatten().collect()
}
