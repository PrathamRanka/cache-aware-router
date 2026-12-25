"""Block-level prefix cache. A block's hash includes the hash of every block before it."""
import hashlib
from collections import OrderedDict

BLOCK = 32  # tokens per cache block


def block_hashes(ids):
    hashes, h = [], b""
    for i in range(0, len(ids) - len(ids) % BLOCK, BLOCK):
        h = hashlib.sha256(h + str(ids[i:i + BLOCK]).encode()).digest()
        hashes.append(h)
    return hashes


class PrefixCache:
    """LRU map: block hash -> per-layer (k, v) tensors for that block."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.blocks = OrderedDict()

    def match(self, hashes):
        """Number of leading blocks already cached."""
        n = 0
        for h in hashes:
            if h not in self.blocks:
                break
            n += 1
        return n

    def get(self, hashes):
        for h in hashes:
            self.blocks.move_to_end(h)
        return [self.blocks[h] for h in hashes]

    def put(self, hashes, present):
        # insert deepest block first so that eviction removes the tail of a prompt before its head
        for i in reversed(range(len(hashes))):
            h = hashes[i]
            if h not in self.blocks:
                s = slice(i * BLOCK, (i + 1) * BLOCK)
                self.blocks[h] = [(k[:, :, s].clone(), v[:, :, s].clone()) for k, v in present]
            self.blocks.move_to_end(h)
        while len(self.blocks) > self.capacity:
            self.blocks.popitem(last=False)
