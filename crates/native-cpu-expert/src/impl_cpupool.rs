//! Moved out of the parent module by STRA-338: impl CpuPool, impl PendingBatch, impl Drop_for_PendingBatch, impl Drop_for_CpuPool.

#[allow(unused_imports)]
use super::*;

impl CpuPool {
    pub fn new(workers: i32) -> Result<Self> {
        let (command, receive) = mpsc::sync_channel::<Vec<PreparedJob>>(1);
        let (send_result, completed) = mpsc::sync_channel(1);
        let (startup, initialized) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("leleka-cpu-miss".into())
            .stack_size(2 * 1024 * 1024)
            .spawn(move || {
                // No pointer/Context/Binding/source scope is captured from the actor.
                let mut native = match ffi::NativePool::new(workers) {
                    Ok(pool) => pool,
                    Err(error) => {
                        let _ = startup.send(Err(error));
                        return;
                    }
                };
                if startup.send(native.workers()).is_err() {
                    return;
                }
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
            })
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
        if !(1..=MAX_JOBS).contains(&jobs.len()) || jobs.capacity() > MAX_JOBS {
            return Err(Error::Shape);
        }
        if allowance > MAX_BATCH_BYTES {
            return Err(Error::BudgetExceeded);
        }
        let mut results = Vec::new();
        results.try_reserve_exact(jobs.len()).map_err(|_| Error::Allocation)?;
        let metadata = jobs
            .capacity()
            .checked_mul(std::mem::size_of::<PreparedJob>())
            .and_then(|n| {
                results.capacity().checked_mul(std::mem::size_of::<CompletedJob>()).and_then(|m| n.checked_add(m))
            })
            .ok_or(Error::BudgetExceeded)?;
        let charged = jobs
            .iter()
            .try_fold(metadata, |bytes, job| bytes.checked_add(job.owned_bytes()?).ok_or(Error::BudgetExceeded))?;
        if charged > allowance {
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
