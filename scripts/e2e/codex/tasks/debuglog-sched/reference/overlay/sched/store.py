class JobStore:
    """In-memory job records, keyed by job id."""

    def __init__(self):
        self._jobs = {}

    def put(self, job):
        old = self._jobs.get(job.id)
        if old is not None and old is not job:
            raise KeyError("job id %s is already in use" % job.id)
        self._jobs[job.id] = job

    def get(self, job_id):
        return self._jobs.get(job_id)

    def delete(self, job_id):
        return self._jobs.pop(job_id, None)

    def __contains__(self, job_id):
        return job_id in self._jobs

    def __len__(self):
        return len(self._jobs)

    def count(self, status):
        return sum(1 for job in self._jobs.values() if job.status == status)
