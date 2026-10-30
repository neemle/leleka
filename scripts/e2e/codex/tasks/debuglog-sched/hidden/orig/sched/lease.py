class Lease:
    def __init__(self, job_id, worker, expires):
        self.job_id = job_id
        self.worker = worker
        self.expires = expires


class LeaseTable:
    """Who is working on which job, and until when."""

    def __init__(self, ttl):
        self.ttl = ttl
        self._leases = {}

    def grant(self, job_id, worker, now):
        lease = Lease(job_id, worker, now + self.ttl)
        self._leases[job_id] = lease
        return lease

    def renew(self, job_id, now):
        lease = self._leases.get(job_id)
        if lease is None:
            return False
        lease.expires = now + self.ttl
        return True

    def release(self, job_id):
        return self._leases.pop(job_id, None)

    def expired(self, now):
        return [lease for lease in self._leases.values() if lease.expires <= now]

    def holder(self, job_id):
        lease = self._leases.get(job_id)
        return lease.worker if lease else None

    def __len__(self):
        return len(self._leases)
