from collections import deque


class JobQueue:
    """FIFO queue with one lane per job kind; workers pop from the lanes they serve."""

    def __init__(self):
        self._lanes = {}
        self._seq = 0
        self._size = 0

    def push(self, job_id, kind):
        self._seq += 1
        self._lanes.setdefault(kind, deque()).append((self._seq, job_id))
        self._size += 1

    def pop(self, kinds):
        """Oldest queued job id among the given kinds, or None."""
        best = None
        for kind in kinds:
            lane = self._lanes.get(kind)
            if lane and (best is None or lane[0][0] < self._lanes[best][0][0]):
                best = kind
        if best is None:
            return None
        self._size -= 1
        return self._lanes[best].popleft()[1]

    def depth(self, kind=None):
        if kind is None:
            return self._size
        return len(self._lanes.get(kind, ()))

    def __len__(self):
        return self._size
