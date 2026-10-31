"""Deterministic discrete-event simulation of the scheduler.

A virtual clock drives clients that submit jobs, workers that run them and the housekeeping timers
of the service. Everything is seeded, so a configuration always produces the same run.
"""

import heapq
import itertools
import random
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from .clock import VirtualClock
from .logs import Log
from .service import Scheduler
from .worker import Worker

FAST_KINDS = ("email", "thumbnail", "invoice")
SLOW_KINDS = ("export",)
ERRORS = {
    "email": "TimeoutError: upstream mailer timed out after 5s",
    "thumbnail": "OSError: image decoder failed",
    "invoice": "ConnectionError: ledger api unavailable",
    "export": "MemoryError: report too large",
}


@dataclass
class SimConfig:
    jobs: int = 30000
    seed: int = 1
    workers: int = 3  # the last `slow_workers` of them serve only the export lane
    slow_workers: int = 1
    rate: float = 1.0  # new jobs per second
    export_prob: float = 1 / 6000
    export_min: float = 2400.0
    export_max: float = 6000.0
    fail_prob: float = 0.01  # first attempt fails, the retry succeeds
    dead_prob: float = 0.0005  # every attempt fails
    heavy_prob: float = 0.004  # fast jobs that take 10-40 s
    dup_prob: float = 0.03  # client sends the same request twice
    hb_interval: float = 40.0
    lease_ttl: float = 120.0
    planted: Dict[int, float] = field(default_factory=dict)  # job number -> export duration
    overrides: Dict[int, float] = field(default_factory=dict)  # job number -> duration
    stalls: Dict[int, Tuple[float, float]] = field(default_factory=dict)  # job number -> (offset, length)
    fail_plan: Dict[int, int] = field(default_factory=dict)  # job number -> failing attempts
    keep_log: bool = False
    log_from: Optional[int] = None  # keep log lines from the moment this job number is submitted
    log_extra: float = 20.0  # seconds to keep going after the last submission when log_from is set


class Plan:
    """What the client submits and how the job will behave when a worker runs it."""

    __slots__ = ("n", "kind", "payload", "key", "client", "dup_delay")


class Run:
    __slots__ = ("token", "job", "start", "end", "stall")

    def __init__(self, token, job, start, end, stall):
        self.token = token
        self.job = job
        self.start = start
        self.end = end
        self.stall = stall


class Sim:
    def __init__(self, cfg):
        self.cfg = cfg
        self.clock = VirtualClock()
        self.log = Log(self.clock, enabled=cfg.keep_log and cfg.log_from is None)
        self.rng_arrival = random.Random(cfg.seed)
        self.rng_tie = random.Random(cfg.seed + 7919)
        self._heap = []
        self._seq = itertools.count()
        self._tokens = itertools.count(1)
        self._foreground = 0
        self._arrived = 0
        self._stop_at = None
        self.service = Scheduler(
            self.clock,
            self.log,
            lease_ttl=cfg.lease_ttl,
            call_later=self.call_later,
            on_complete=self._completed,
            on_dead=self._dead,
        )
        fast = cfg.workers - cfg.slow_workers
        self.workers = [Worker("w%d" % (i + 1), FAST_KINDS, self.service, self.log) for i in range(fast)]
        self.workers += [Worker("w%d" % (fast + i + 1), SLOW_KINDS, self.service, self.log) for i in range(cfg.slow_workers)]
        self.runs = {}
        self.credits = {}
        self.dead = {}
        self.executed = {}
        self.vanished = 0
        self.events = 0

    # ------------------------------------------------------------------ event loop

    def at(self, t, fn, *args, background=False):
        if not background:
            self._foreground += 1
        heapq.heappush(self._heap, (t, self.rng_tie.random(), next(self._seq), background, fn, args))

    def call_later(self, delay, fn):
        self.at(self.clock.now() + delay, fn)

    def run(self):
        self.at(0.0, self.arrive)
        self.at(10.0, self.tick_reap, background=True)
        self.at(30.0, self.tick_flush, background=True)
        while self._heap:
            t, _tie, _seq, background, fn, args = heapq.heappop(self._heap)
            if not background:
                self._foreground -= 1
            elif self._foreground == 0:
                break  # only housekeeping timers are left
            if self._stop_at is not None and t > self._stop_at:
                break
            self.clock.advance_to(t)
            self.events += 1
            fn(*args)
        return self.summary()

    # ------------------------------------------------------------------ clients

    def plan(self, n):
        cfg = self.cfg
        r = random.Random(cfg.seed * 1000003 + n)
        p = Plan()
        p.n = n
        if n in cfg.planted:
            p.kind, dur = "export", cfg.planted[n]
        elif r.random() < cfg.export_prob:
            p.kind, dur = "export", r.uniform(cfg.export_min, cfg.export_max)
        else:
            pick = r.random()
            p.kind = "email" if pick < 0.55 else ("thumbnail" if pick < 0.85 else "invoice")
            dur = {"email": r.uniform(0.3, 1.6), "thumbnail": r.uniform(0.8, 3.0), "invoice": r.uniform(0.5, 2.0)}[p.kind]
            if r.random() < cfg.heavy_prob:
                dur = r.uniform(10.0, 40.0)
        dur = cfg.overrides.get(n, dur)
        roll = r.random()
        fail = 1 if roll < cfg.fail_prob else (99 if roll > 1.0 - cfg.dead_prob else 0)
        fail = cfg.fail_plan.get(n, fail)
        p.payload = {"n": n, "dur": dur, "fail": fail}
        p.key = "k-%08x" % ((n * 2654435761 + cfg.seed) & 0xFFFFFFFF)
        p.client = "c%03d" % r.randrange(1, 400)
        p.dup_delay = r.uniform(2.0, 40.0) if r.random() < cfg.dup_prob else None
        return p

    def arrive(self):
        cfg = self.cfg
        n = self._arrived + 1
        self._arrived = n
        if cfg.log_from is not None and n == cfg.log_from:
            self.log.enabled = True
        p = self.plan(n)
        now = self.clock.now()
        self.service.submit(p.kind, p.payload, p.key, p.client)
        if p.dup_delay is not None:
            self.at(now + p.dup_delay, self.resubmit, p)
        if p.kind != "export":
            self.at(now + 90.0, self.check_timeout, p)
        if n < cfg.jobs:
            self.at(now + self.rng_arrival.expovariate(cfg.rate), self.arrive)
        elif cfg.log_from is not None:
            self._stop_at = now + cfg.log_extra
        self.dispatch()

    def resubmit(self, p):
        self.service.submit(p.kind, p.payload, p.key, p.client)
        self.dispatch()

    def check_timeout(self, p):
        """Clients that have seen no result after 90 s send the request again."""
        if not self.executed.get(p.n) and not self.dead.get(p.n):
            self.resubmit(p)

    # ------------------------------------------------------------------ workers

    def dispatch(self):
        if not len(self.service.queue):
            return
        for w in self.workers:
            if w.idle:
                job = w.poll()
                if job is not None:
                    self.start(w, job)

    def start(self, w, job):
        cfg = self.cfg
        now = self.clock.now()
        stall = cfg.stalls.get(job.payload["n"])
        end = now + job.payload["dur"] + (stall[1] if stall else 0.0)
        token = next(self._tokens)
        self.runs[w.name] = Run(token, job, now, end, stall)
        self.at(end, self.finish, w, token)
        if end - now > cfg.hb_interval:
            self.at(now + cfg.hb_interval, self.beat, w, token)

    def beat(self, w, token):
        run = self.runs.get(w.name)
        if run is None or run.token != token:
            return
        now = self.clock.now()
        frozen = run.stall is not None and run.start + run.stall[0] <= now < run.start + run.stall[0] + run.stall[1]
        if not frozen and not w.heartbeat():
            del self.runs[w.name]
            self.vanished += 1
            self.dispatch()
            return
        if now + self.cfg.hb_interval < run.end:
            self.at(now + self.cfg.hb_interval, self.beat, w, token)

    def finish(self, w, token):
        run = self.runs.get(w.name)
        if run is None or run.token != token:
            return
        del self.runs[w.name]
        job = run.job
        n = job.payload["n"]
        if job.attempts <= job.payload["fail"]:
            w.fail(ERRORS[job.kind])
        else:
            self.executed[n] = self.executed.get(n, 0) + 1
            w.complete()
        self.dispatch()

    def _completed(self, job):
        n = job.payload["n"]
        self.credits[n] = self.credits.get(n, 0) + 1

    def _dead(self, job):
        n = job.payload["n"]
        self.dead[n] = self.dead.get(n, 0) + 1

    # ------------------------------------------------------------------ housekeeping

    def tick_reap(self):
        self.service.reap()
        self.dispatch()
        self.at(self.clock.now() + 10.0, self.tick_reap, background=True)

    def tick_flush(self):
        self.service.flush_metrics()
        self.at(self.clock.now() + 30.0, self.tick_flush, background=True)

    # ------------------------------------------------------------------ result

    def summary(self):
        n = self._arrived
        lost = [i for i in range(1, n + 1) if not self.credits.get(i) and not self.dead.get(i)]
        dup = [i for i in range(1, n + 1) if self.credits.get(i, 0) > 1 or self.executed.get(i, 0) > 1]
        return {
            "submitted": n,
            "completed": sum(1 for i in range(1, n + 1) if self.credits.get(i)),
            "dead": len(self.dead),
            "lost": len(lost),
            "lost_sample": lost[:5],
            "duplicated": len(dup),
            "vanished": self.vanished,
            "lease_expired": self.service.metrics.get("lease_expired"),
            "dedupe_hits": self.service.metrics.get("dedupe_hits"),
            "virtual_seconds": round(self.clock.now(), 1),
            "events": self.events,
        }
