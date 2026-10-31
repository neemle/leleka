"""The scheduler service: submit, claim, heartbeat, ack/fail and the lease reaper."""

from .dedupe import Deduper
from .ids import IdGenerator
from .lease import LeaseTable
from .metrics import Metrics
from .model import DEAD, DONE, LEASED, QUEUED, RETRY_WAIT, Job
from .queue import JobQueue
from .retry import RetryPolicy
from .store import JobStore


class Scheduler:
    def __init__(
        self,
        clock,
        log,
        lease_ttl=120.0,
        dedupe_window=900.0,
        policy=None,
        call_later=None,
        on_complete=None,
        on_dead=None,
    ):
        self.clock = clock
        self.log = log
        self.ids = IdGenerator()
        self.store = JobStore()
        self.queue = JobQueue()
        self.leases = LeaseTable(lease_ttl)
        self.dedupe = Deduper(dedupe_window)
        self.policy = policy or RetryPolicy()
        self.metrics = Metrics(log)
        self.call_later = call_later
        self.on_complete = on_complete
        self.on_dead = on_dead

    def submit(self, kind, payload, key, client):
        """Accept a job; a repeated key returns the id of the earlier submission."""
        now = self.clock.now()
        known = self.dedupe.lookup(key, now)
        if known is not None:
            self.metrics.inc("dedupe_hits")
            self.log.info("service", "dedupe hit key=%s job=%s, not enqueued", key, known)
            return known
        job = Job(self.ids.next_id(), kind, payload, key, client, now)
        self.store.put(job)
        self.queue.push(job.id, kind)
        self.dedupe.remember(key, job.id, now)
        self.metrics.inc("submitted")
        self.metrics.depth += 1
        self.log.info("service", "accepted job=%s kind=%s client=%s key=%s", job.id, kind, client, key)
        return job.id

    def claim(self, worker, kinds):
        """Hand the oldest matching job to a worker and lease it."""
        while True:
            job_id = self.queue.pop(kinds)
            if job_id is None:
                return None
            job = self.store.get(job_id)
            if job is None:
                self.log.warn("service", "claim of unknown job %s by %s, dropped", job_id, worker)
                continue
            job.status = LEASED
            job.worker = worker
            job.attempts += 1
            self.leases.grant(job.id, worker, self.clock.now())
            self.metrics.depth -= 1
            self.log.info(
                "lease", "lease granted job=%s worker=%s ttl=%ds attempt=%d", job.id, worker, self.leases.ttl, job.attempts
            )
            return job

    def heartbeat(self, job_id, worker):
        """Extend the lease of a running job; False means the job is gone."""
        if self.store.get(job_id) is None:
            return False
        if not self.leases.renew(job_id, self.clock.now()):
            return False
        self.log.info("lease", "lease renewed job=%s worker=%s ttl=%ds", job_id, worker, self.leases.ttl)
        return True

    def ack(self, job_id, worker):
        """A worker finished a job: drop the record and report the completion."""
        job = self.store.get(job_id)
        if job is None:
            self.log.warn("service", "ack for unknown job %s worker=%s", job_id, worker)
            return False
        job.status = DONE
        self.store.delete(job_id)
        self.leases.release(job_id)
        self.metrics.inc("done")
        self.log.info("service", "ack job=%s worker=%s attempts=%d", job_id, worker, job.attempts)
        if self.on_complete:
            self.on_complete(job)
        return True

    def fail(self, job_id, worker, error):
        """A worker reports a failed attempt: retry with backoff or give up."""
        job = self.store.get(job_id)
        if job is None:
            self.log.warn("service", "failure report for unknown job %s worker=%s", job_id, worker)
            return False
        self.leases.release(job_id)
        if self.policy.exhausted(job.attempts):
            job.status = DEAD
            self.store.delete(job_id)
            self.metrics.inc("dead")
            self.log.error("service", "job %s dead after %d attempts: %s", job_id, job.attempts, error)
            if self.on_dead:
                self.on_dead(job)
            return False
        delay = self.policy.delay(job.attempts)
        job.status = RETRY_WAIT
        self.metrics.inc("retries")
        self.log.warn(
            "service",
            "job %s failed attempt=%d/%d: %s; retry in %.1fs",
            job_id,
            job.attempts,
            self.policy.max_attempts,
            error,
            delay,
        )
        self.call_later(delay, lambda: self.requeue(job_id))
        return True

    def requeue(self, job_id):
        job = self.store.get(job_id)
        if job is None:
            self.log.warn("service", "requeue of unknown job %s", job_id)
            return
        job.status = QUEUED
        job.worker = None
        self.queue.push(job.id, job.kind)
        self.log.info("service", "requeued job=%s attempt=%d", job.id, job.attempts + 1)

    def reap(self):
        """Take back the jobs of workers that stopped renewing their lease."""
        now = self.clock.now()
        for lease in self.leases.expired(now):
            self.leases.release(lease.job_id)
            job = self.store.get(lease.job_id)
            if job is None:
                self.log.warn("lease", "expired lease for unknown job %s worker=%s", lease.job_id, lease.worker)
                continue
            self.metrics.inc("lease_expired")
            self.log.warn(
                "lease", "lease expired job=%s worker=%s, no heartbeat for %ds; requeued", job.id, lease.worker, self.leases.ttl
            )
            job.status = QUEUED
            job.worker = None
            self.queue.push(job.id, job.kind)
        self.dedupe.prune(now)

    def flush_metrics(self):
        self.metrics.flush(len(self.queue), len(self.leases))
