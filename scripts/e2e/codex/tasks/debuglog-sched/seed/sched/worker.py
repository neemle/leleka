"""Worker side of the protocol: claim, heartbeat, then ack or fail."""

SLOW_SECONDS = 10.0
SLOW_SECONDS_BY_KIND = {"export": 7200.0}


class Worker:
    def __init__(self, name, kinds, service, log):
        self.name = name
        self.kinds = tuple(kinds)
        self.service = service
        self.log = log
        self.current = None
        self.started_at = 0.0

    @property
    def idle(self):
        return self.current is None

    def poll(self):
        """Ask the scheduler for work; returns the claimed job or None."""
        job = self.service.claim(self.name, self.kinds)
        if job is not None:
            self.current = job
            self.started_at = self.service.clock.now()
        return job

    def heartbeat(self):
        """Renew the lease of the running job; abandon the job if the scheduler lost it."""
        job = self.current
        if self.service.heartbeat(job.id, self.name):
            return True
        self.log.error(
            "worker",
            "job %s vanished: lease expired while running (worker=%s kind=%s attempt=%d)",
            job.id,
            self.name,
            job.kind,
            job.attempts,
        )
        self.current = None
        return False

    def complete(self):
        job = self.current
        self.current = None
        took = self.service.clock.now() - self.started_at
        if took > SLOW_SECONDS_BY_KIND.get(job.kind, SLOW_SECONDS):
            self.log.warn("worker", "slow job %s worker=%s kind=%s took %.1fs", job.id, self.name, job.kind, took)
        return self.service.ack(job.id, self.name)

    def fail(self, error):
        job = self.current
        self.current = None
        return self.service.fail(job.id, self.name, error)
