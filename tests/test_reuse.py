"""Reusing cached KV must give the same answer as computing from scratch."""
import os
import sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import TinyLM
from worker import Worker


def test_cached_prefill_matches_full_prefill():
    torch.manual_seed(0)
    model = TinyLM().eval()
    system = list(range(128))
    warm = Worker(model, 64)
    warm.prefill(system + [1, 2, 3])
    cached, reused, _ = warm.prefill(system + [7, 8, 9])
    fresh, zero, _ = Worker(model, 64).prefill(system + [7, 8, 9])
    assert reused == 128 and zero == 0
    assert torch.allclose(cached, fresh, atol=1e-4)


if __name__ == "__main__":
    test_cached_prefill_matches_full_prefill()
    print("ok: cached and fresh logits match")
