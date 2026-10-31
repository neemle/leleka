class Deduper:
    """Remembers idempotency keys for a while so client retries do not create second jobs."""

    def __init__(self, window):
        self.window = window
        self._seen = {}

    def lookup(self, key, now):
        entry = self._seen.get(key)
        if entry is not None and now - entry[1] <= self.window:
            return entry[0]
        return None

    def remember(self, key, job_id, now):
        self._seen[key] = (job_id, now)

    def prune(self, now):
        stale = [k for k, (_job, ts) in self._seen.items() if now - ts > self.window]
        for key in stale:
            del self._seen[key]
        return len(stale)

    def __len__(self):
        return len(self._seen)
