"""Three routing policies. Each returns the index of the worker to use."""
from cache import block_hashes


class RoundRobin:
    name = "round robin"

    def __init__(self):
        self.i = -1

    def pick(self, workers, ids):
        self.i = (self.i + 1) % len(workers)
        return self.i


class CacheAware:
    """score = blocks to compute + load_weight * requests in flight. Lowest wins."""

    def __init__(self, load_weight, name):
        self.load_weight, self.name = load_weight, name

    def pick(self, workers, ids):
        hashes = block_hashes(ids)

        def score(i):
            w = workers[i]
            missing = len(hashes) - w.cache.match(hashes)
            # ties go to the least loaded, then least used worker
            return (missing + self.load_weight * len(w.inflight), len(w.inflight), w.served)

        return min(range(len(workers)), key=score)
