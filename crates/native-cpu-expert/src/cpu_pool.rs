//! CpuPool: a single actor thread that owns the native expert pool and serves one batch of prepared jobs at a time
//! over channels; PendingBatch joins the result, and either type's drop drains or stops the native workers safely.

use super::{
    CompletedJob, CpuPool, Error, MAX_BATCH_BYTES, MAX_JOBS, PendingBatch, PhantomData, PreparedJob, Result, ffi, mpsc,
    thread,
};

/// The actor thread: build the native pool, report its worker count (or the failure), then serve batches until the
/// command channel closes or a native failure closes the coordinator.
fn actor_main(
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
    serve(native, receive, send_result);
}
/// Compute received batches until the command channel closes, the result channel closes or a native failure closes the
/// coordinator forever.
fn serve(
    mut native: ffi::NativePool,
    receive: mpsc::Receiver<Vec<PreparedJob>>,
    send_result: mpsc::SyncSender<Result<Vec<PreparedJob>>>,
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
impl CpuPool {
    pub fn new(workers: i32) -> Result<Self> {
        let (command, receive) = mpsc::sync_channel::<Vec<PreparedJob>>(1);
        let (send_result, completed) = mpsc::sync_channel(1);
        let (startup, initialized) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("leleka-cpu-miss".into())
            .stack_size(2 * 1024 * 1024)
            .spawn(move || actor_main(workers, receive, send_result, startup))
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
    /// Bytes a batch is charged: the job and result vectors' capacity plus every job's owned bytes.
    fn charged_bytes(jobs: &[PreparedJob], (jobs_cap, results_cap): (usize, usize)) -> Result<usize> {
        let metadata = jobs_cap
            .checked_mul(std::mem::size_of::<PreparedJob>())
            .and_then(|n| results_cap.checked_mul(std::mem::size_of::<CompletedJob>()).and_then(|m| n.checked_add(m)))
            .ok_or(Error::BudgetExceeded)?;
        jobs.iter().try_fold(metadata, |bytes, job| bytes.checked_add(job.owned_bytes()?).ok_or(Error::BudgetExceeded))
    }
    /// The pool is open and idle, and the batch has an admissible size and byte allowance.
    fn admit(&self, jobs: &Vec<PreparedJob>, allowance: usize) -> Result<()> {
        if self.failed || self.in_flight {
            return Err(Error::Closed);
        }
        if !(1..=MAX_JOBS).contains(&jobs.len()) || jobs.capacity() > MAX_JOBS {
            return Err(Error::Shape);
        }
        if allowance > MAX_BATCH_BYTES {
            return Err(Error::BudgetExceeded);
        }
        Ok(())
    }
    pub fn start(&mut self, jobs: Vec<PreparedJob>, allowance: usize) -> Result<PendingBatch<'_>> {
        self.admit(&jobs, allowance)?;
        let mut results = Vec::new();
        results.try_reserve_exact(jobs.len()).map_err(|_| Error::Allocation)?;
        if Self::charged_bytes(&jobs, (jobs.capacity(), results.capacity()))? > allowance {
            return Err(Error::BudgetExceeded);
        }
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
