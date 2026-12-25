# cache-aware-router

A small PyTorch demo of KV-cache-aware routing for LLM serving.

![cache-aware routing](docs/diagram.png)

## Run it

```bash
pip install -r requirements.txt
python tests/test_reuse.py   # cached output must equal full recompute
python bench.py              # compare routing policies
```

## How it works

1. A prompt is split into 32-token blocks. Each block hash includes all blocks before it.
2. Each worker keeps an LRU cache of the (key, value) tensors per block.
3. The router picks the lowest `blocks_to_compute + load_weight * requests_in_flight`.
4. The worker reuses cached tensors and runs the model only on the remaining tokens.

| file | what is in it |
|---|---|
| `model.py` | tiny transformer with a KV cache |
| `cache.py` | block hashing and LRU cache |
| `worker.py` | prefill with reuse |
| `router.py` | routing policies |
| `bench.py` | traffic and comparison |

## Results (seed 7, 600 requests, 4 workers, 1 CPU thread)

| policy | tokens reused | busiest worker | mean prefill |
|---|---|---|---|
| round robin | 57.1% | 25.0% | 59.6 ms |
| cache only | 92.8% | 38.3% | 15.0 ms |
| cache aware (weight 4) | 92.3% | 33.8% | 15.2 ms |
| load heavy (weight 16) | 80.7% | 25.2% | 29.6 ms |

Timings depend on your machine.

## Limits

- One process simulates all workers. No GPUs, network or real queueing.
- Random model weights: this measures compute, not output quality.
- Only prefill is timed. Load is a count of requests that finish after 8 ticks.
- The router reads each cache directly, so its view is never stale.
- Traffic is synthetic: 12 system prompts with skewed popularity.
