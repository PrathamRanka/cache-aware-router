"""One simulated GPU worker: its own KV cache and its own queue depth."""
import time
import torch
from cache import BLOCK, PrefixCache, block_hashes


class Worker:
    def __init__(self, model, capacity_blocks):
        self.model = model
        self.cache = PrefixCache(capacity_blocks)
        self.inflight = []  # finish ticks
        self.served = 0

    @torch.inference_mode()
    def prefill(self, ids):
        """Returns (next-token logits, tokens reused, seconds)."""
        start = time.perf_counter()
        hashes = block_hashes(ids)
        # always recompute at least the last token, we need its logits
        usable = hashes[:(len(ids) - 1) // BLOCK]
        hit = self.cache.match(usable)
        past = None
        if hit:
            chunks = self.cache.get(usable[:hit])
            past = [
                (torch.cat([c[layer][0] for c in chunks], dim=2),
                 torch.cat([c[layer][1] for c in chunks], dim=2))
                for layer in range(len(chunks[0]))
            ]
        new = torch.tensor([ids[hit * BLOCK:]])
        logits, present = self.model(new, past)
        self.cache.put(hashes, present)
        return logits, hit * BLOCK, time.perf_counter() - start
