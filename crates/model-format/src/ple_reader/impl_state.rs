//! Moved out of the parent module by STRA-338: impl State, impl Shared, impl Drop_for_Ticket.

#[allow(unused_imports)]
use super::*;


impl State {
    pub(super) fn record_latency(&mut self, us: f64) {
        self.stats.read_us_sum += us;
        if self.stats.read_us.len() < LATENCY_RING {
            self.stats.read_us.push(us as f32);
        } else {
            self.stats.read_us[self.ring_pos % LATENCY_RING] = us as f32;
            self.ring_pos += 1;
        }
    }

    /// A job that will never run: its ticket no longer waits for it.
    pub(super) fn cancel_queued(&mut self) {
        let queued: Vec<Job> = self.queue.drain(..).collect();
        for job in queued {
            self.release(job.ticket);
        }
    }

    pub(super) fn release(&mut self, ticket: u32) {
        if let Some(t) = self.tickets.get_mut(&ticket) {
            t.pending = t.pending.saturating_sub(1);
        }
    }

    pub(super) fn fail(&mut self, message: &str) {
        if self.error.is_none() {
            self.error = Some(PleError(format!("PleReader: {message}")));
        }
        self.cancel_queued();
    }

    /// When the next keep-alive read is due, or `None` when none is: it is off,
    /// the reader failed, or no rows were asked for within the window (the SSD
    /// may then sleep; the next `issue` re-arms it).
    pub(super) fn keepalive_due(&self, now: Instant) -> Option<Instant> {
        let k = &self.keep;
        let issued = k.last_issue?;
        if k.period.is_zero() || self.error.is_some() || now.duration_since(issued) > k.window {
            return None;
        }
        Some(k.last_read.unwrap_or(issued) + k.period)
    }
}

impl Shared {
    /// Run one job: the read happens outside the lock.
    pub(super) fn run(&self, job: Job, issued: Instant, delay: Duration) {
        let mut buf = AlignedBuf::new(2 * PAGE);
        let length = job.read.length;
        // A source that panics is a failed read like any other: the worker survives, the reader fails and every ticket is released.
        // Unwinding past this point would end the worker with the job's ticket still pending, and its `collect` would wait for ever.
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            read_full_at(self.source.as_ref(), buf.window(length), job.read.offset)
        }))
        .unwrap_or_else(|_| Err(io::Error::other("the page source panicked")));
        let mut late = false;
        if !delay.is_zero() {
            let spent = issued.elapsed();
            if spent < delay {
                late = true;
                thread::sleep(delay - spent);
            }
        }
        let mut st = lock(&self.state);
        st.inflight -= 1;
        if late {
            st.stats.late_injected += 1;
        }
        let elapsed_us = issued.elapsed().as_secs_f64() * 1e6;
        if job.keepalive {
            // A failed keep-alive turns the keep-alive off, not the reader.
            match read {
                Ok(_) => {
                    st.stats.keepalive_reads += 1;
                    st.stats.keepalive_us_max = st.stats.keepalive_us_max.max(elapsed_us);
                }
                Err(_) => st.keep.period = Duration::ZERO,
            }
            drop(st);
            self.work.notify_all();
            self.done.notify_all();
            return;
        }
        match read {
            Err(e) => {
                st.fail(&format!("a table read failed ({e})"));
                st.release(job.ticket);
            }
            Ok(bytes) => {
                st.record_latency(elapsed_us);
                st.stats.bytes += bytes as u64;
                let rb = self.cfg.row_bytes;
                if job.read.uses.iter().any(|u| u.in_page + rb > bytes) {
                    st.fail("short read inside the table");
                    st.release(job.ticket);
                } else {
                    let data = buf.window(length);
                    for u in &job.read.uses {
                        let row = &data[u.in_page..u.in_page + rb];
                        if let Some(t) = st.tickets.get_mut(&job.ticket) {
                            t.out[u.slot * rb..(u.slot + 1) * rb].copy_from_slice(row);
                        }
                        st.cache.insert(u.row, row);
                    }
                    st.release(job.ticket);
                }
            }
        }
        drop(st);
        self.work.notify_all();
        self.done.notify_all();
    }

    /// Take the next job (marking it in flight) or `None` when there is none.
    pub(super) fn start(&self, st: &mut State) -> Option<(Job, Instant, Duration)> {
        let job = st.queue.pop_front()?;
        let now = Instant::now();
        st.inflight += 1;
        st.keep.last_read = Some(now);
        if !job.keepalive {
            st.stats.reads += 1;
        }
        Some((job, now, st.delay))
    }

    pub(super) fn worker(self: &Arc<Self>) {
        loop {
            let started = {
                let mut st = lock(&self.state);
                loop {
                    if st.stop && st.queue.is_empty() {
                        return;
                    }
                    if let Some(started) = self.start(&mut st) {
                        break started;
                    }
                    st = self.work.wait(st).unwrap_or_else(|p| p.into_inner());
                }
            };
            self.run(started.0, started.1, started.2);
        }
    }

    pub(super) fn keepalive_worker(self: &Arc<Self>) {
        let mut st = lock(&self.state);
        while !st.stop {
            let now = Instant::now();
            match st.keepalive_due(now) {
                None => st = self.keep_cv.wait(st).unwrap_or_else(|p| p.into_inner()),
                Some(due) if now >= due => {
                    if st.queue.is_empty() && st.inflight == 0 {
                        // One page of the table, a different one each time, so the
                        // SSD really reads (not its controller's buffer).
                        st.keep.rng ^= st.keep.rng << 13;
                        st.keep.rng ^= st.keep.rng >> 7;
                        st.keep.rng ^= st.keep.rng << 17;
                        let first = self.cfg.table_offset / PAGE as u64;
                        let end = (self.cfg.table_offset
                            + self.cfg.n_rows * self.cfg.row_bytes as u64)
                            / PAGE as u64;
                        let page = first
                            + if end > first {
                                st.keep.rng % (end - first)
                            } else {
                                0
                            };
                        st.queue.push_back(Job {
                            read: PlannedRead {
                                offset: page * PAGE as u64,
                                length: PAGE,
                                uses: Vec::new(),
                            },
                            ticket: 0,
                            keepalive: true,
                        });
                        self.work.notify_one();
                    }
                    // Re-evaluate after the period (or when woken).
                    let wait = st.keep.period.max(Duration::from_millis(1));
                    st = self
                        .keep_cv
                        .wait_timeout(st, wait)
                        .unwrap_or_else(|p| p.into_inner())
                        .0;
                }
                Some(due) => {
                    let wait = (due - now).max(Duration::from_millis(1));
                    st = self
                        .keep_cv
                        .wait_timeout(st, wait)
                        .unwrap_or_else(|p| p.into_inner())
                        .0;
                }
            }
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        lock(&self.shared.state).tickets.remove(&self.id);
    }
}
