from sched.clock import VirtualClock
from sched.logs import Log
from sched.service import Scheduler


def make_scheduler(**kwargs):
    clock = VirtualClock()
    log = Log(clock)
    later = []
    sched = Scheduler(clock, log, call_later=lambda delay, fn: later.append((clock.now() + delay, fn)), **kwargs)
    sched.pending = later
    return sched


def submit(sched, n, kind="email"):
    return sched.submit(kind, {"n": n}, "key-%d" % n, "c001")
