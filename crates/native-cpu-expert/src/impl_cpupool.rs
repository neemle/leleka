//! Moved out of the parent module by STRA-338: CpuPool, PendingBatch and their Drop impls.

#[allow(unused_imports)]
use super::*;

/// The coordinator thread: creates the native pool, reports its worker count (or the error) to `startup`, then serves
/// batches until the command channel closes.
fn run_coordinator(
    workers: i32,
    receive: mpsc::Receiver<Vec<PreparedJob>>,
    send_result: mpsc::SyncSender<Result<Vec<PreparedJob>>>,
    startup: mpsc::SyncSender<Result<usize>>,
) {
    // No pointer/Context/Binding/source scope is captured from the actor.
    let native = match ffi::NativePool::new(workers) {
        Ok(pool) => pool,
        Err(error) => {
            let _ = startup.send(Err(error));
            return;
        }
    };
    if startup.send(native.workers()).is_err() {
        return;
    }
    serve_batches(native, &receive, &send_result);
}

/// Computes every received batch and sends it back, until the actor closes the channel, drops the result channel, or a
/// native failure closes the coordinator for good.
fn serve_batches(
    mut native: ffi::NativePool,
    receive: &mpsc::Receiver<Vec<PreparedJob>>,
    send_result: &mpsc::SyncSender<Result<Vec<PreparedJob>>>,
) {
    while let Ok(mut jobs) = receive.recv() {
        let result = native.compute_batch(&mut jobs);
        if matches!(result, Err(Error::NativeFailure | Error::Allocation)) {
            // A caught native exception might leave completion uncertain.
            // Keep every job owner live until the original pool's stop
            // and join completes, then close this coordinator forever.
            drop(native);
            drop(jobs);
            let _ = send_result.send(result.map(|()| Vec::new()));
            return;
        }
        let result = result.map(|()| jobs);
        if send_result.send(result).is_err() {
            break;
        }
    }
    // NativePool is destroyed here; original destructor joins all workers.
}

/// The result vector of a batch of `jobs` once the jobs are admitted: 1..=MAX_JOBS jobs in a vector of at most that
/// capacity, within `allowance` and the batch ceiling. `Shape`, `BudgetExceeded` or `Allocation` otherwise.
fn admit_batch(jobs: &Vec<PreparedJob>, allowance: usize) -> Result<Vec<CompletedJob>> {
    if !(1..=MAX_JOBS).contains(&jobs.len()) || jobs.capacity() > MAX_JOBS {
        return Err(Error::Shape);
    }
    if allowance > MAX_BATCH_BYTES {
        return Err(Error::BudgetExceeded);
    }
    let mut results = Vec::new();
    results.try_reserve_exact(jobs.len()).map_err(|_| Error::Allocation)?;
    if batch_charge(jobs, &results)? > allowance {
        return Err(Error::BudgetExceeded);
    }
    Ok(results)
}

/// The bytes a batch is charged: the metadata of the job and result vectors plus the bytes every job owns.
fn batch_charge(jobs: &Vec<PreparedJob>, results: &Vec<CompletedJob>) -> Result<usize> {
    let results_bytes = results.capacity().checked_mul(std::mem::size_of::<CompletedJob>());
    let metadata = jobs
        .capacity()
        .checked_mul(std::mem::size_of::<PreparedJob>())
        .and_then(|n| results_bytes.and_then(|m| n.checked_add(m)))
        .ok_or(Error::BudgetExceeded)?;
    jobs.iter().try_fold(metadata, |bytes, job| bytes.checked_add(job.owned_bytes()?).ok_or(Error::BudgetExceeded))
}

impl CpuPool {
    pub fn new(workers: i32) -> Result<Self> {
        let (command, receive) = mpsc::sync_channel::<Vec<PreparedJob>>(1);
        let (send_result, completed) = mpsc::sync_channel(1);
        let (startup, initialized) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("leleka-cpu-miss".into())
            .stack_size(2 * 1024 * 1024)
            .spawn(move || run_coordinator(workers, receive, send_result, startup))
            .map_err(|_| Error::Allocation)?;
        match initialized.recv().unwrap_or(Err(Error::NativeFailure)) {
            Ok(workers) => Ok(Self {
                command: Some(command),
                completed,
                worker: Some(worker),
                workers,
                failed: false,
                in_flight: false,
                _actor: PhantomData,
            }),
            Err(error) => {
                drop(command);
                let _ = worker.join();
                Err(error)
            }
        }
    }
    pub fn workers(&self) -> usize {
        self.workers
    }
    pub fn start(&mut self, jobs: Vec<PreparedJob>, allowance: usize) -> Result<PendingBatch<'_>> {
        if self.failed || self.in_flight {
            return Err(Error::Closed);
        }
        let results = admit_batch(&jobs, allowance)?;
        if self.command.as_ref().ok_or(Error::Closed)?.send(jobs).is_err() {
            self.failed = true;
            return Err(Error::Closed);
        }
        self.in_flight = true;
        Ok(PendingBatch { pool: self, results, consumed: false })
    }
}
impl PendingBatch<'_> {
    pub fn join(mut self) -> Result<Vec<CompletedJob>> {
        let result = self.pool.completed.recv().unwrap_or(Err(Error::NativeFailure));
        self.pool.in_flight = false;
        self.consumed = true;
        match result {
            Ok(jobs) => {
                for job in jobs {
                    self.results.push(CompletedJob { values: job.output });
                }
                Ok(std::mem::take(&mut self.results))
            }
            Err(error) => {
                if matches!(error, Error::NativeFailure | Error::Allocation | Error::Closed) {
                    self.pool.failed = true;
                }
                Err(error)
            }
        }
    }
}
impl Drop for PendingBatch<'_> {
    fn drop(&mut self) {
        if !self.consumed {
            // Cancellation/unwind drains all native consumers, then discards.
            // No borrowed source/device owner is on this thread or command.
            let result = self.pool.completed.recv();
            self.pool.in_flight = false;
            if matches!(result, Err(_) | Ok(Err(Error::NativeFailure | Error::Allocation | Error::Closed))) {
                self.pool.failed = true;
            }
        }
    }
}
impl Drop for CpuPool {
    fn drop(&mut self) {
        drop(self.command.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
