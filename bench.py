"""Compare routing policies on the same traffic. Run: python bench.py"""
import argparse
import random
import statistics
import torch
from model import TinyLM
from router import CacheAware, RoundRobin
from worker import Worker

SYSTEM_LEN, QUESTION_LEN = 768, 32


def make_traffic(n, vocab, seed):
    """12 'apps', each with a long fixed system prompt. A few apps get most of the traffic."""
    rng = random.Random(seed)
    prompts = [[rng.randrange(vocab) for _ in range(SYSTEM_LEN)] for _ in range(12)]
    weights = [1 / (i + 1) ** 1.2 for i in range(len(prompts))]
    return [rng.choices(prompts, weights)[0] + [rng.randrange(vocab) for _ in range(QUESTION_LEN)]
            for _ in range(n)]


def run(policy, model, traffic, n_workers=4, capacity=100, duration=8):
    workers = [Worker(model, capacity) for _ in range(n_workers)]
    reused, times = 0, []
    for tick, ids in enumerate(traffic):
        for w in workers:
            w.inflight = [end for end in w.inflight if end > tick]
        w = workers[policy.pick(workers, ids)]
        _, hit, seconds = w.prefill(ids)
        w.inflight.append(tick + duration)
        w.served += 1
        reused += hit
        times.append(seconds * 1000)
    total = sum(len(t) for t in traffic)
    return (100 * reused / total, 100 * max(w.served for w in workers) / len(traffic),
            statistics.mean(times))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    model = TinyLM().eval()
    traffic = make_traffic(args.requests, model.vocab, args.seed)
    run(RoundRobin(), model, traffic[:30])  # warm up
    print(f"{'policy':<18}{'tokens reused':>15}{'busiest worker':>16}{'mean prefill':>17}")
    for p in (RoundRobin(), CacheAware(0, "cache only"), CacheAware(4, "cache aware"),
              CacheAware(16, "load heavy")):
        reused, busiest, ms = run(p, model, traffic)
        print(f"{p.name:<18}{reused:>14.1f}%{busiest:>15.1f}%{ms:>14.1f} ms")
