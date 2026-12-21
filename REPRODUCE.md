# Reproducing the comparison

## Start with the controls

The [quick start](README.md) reruns the statistical checks and a local SSE simulation using Python 3.12. No pip install is required for the client. The local fixture emits 101 synthetic text pieces 30 ms apart, using a monotonic clock. The three paths are direct, line forwarding and a proxy that holds at least 4,096 bytes until flush or EOF. Client reads less than 0.25 ms apart from the start of a burst are grouped.

The six trials per path should deliver 101 pieces. The direct and forwarding controls should have at least 90 visible bursts and no pauses above 500 ms. The strict buffer should give three bursts and two pauses above 500 ms per request. A busy client can introduce scheduling delays. Investigate failed controls before interpreting live results.

## Optional live protocol

Only use a dedicated GPU host you control. These instructions do not provision a machine, create accounts, change a global Nginx configuration or stop existing servers. A cloud instance and model download can incur charges.

The archived experiment ran on 2026-12-20 on one A40 (46,068 MiB, driver 595.112.13, 300 W limit), Ubuntu 24.04, Python 3.12.3, vLLM 0.35.0 and Nginx 1.24.0. It used Qwen/Qwen2.5-7B-Instruct with bfloat16 and a 16,384-token context ceiling. The source lacks a pinned model revision, container digest and complete launch log. Record these for new measurements. Expect variation in absolute timings.

Use an isolated installation with those versions, the model available locally and ports 8000, 8080, 8082 and 8083 free. Run from the repository root in three terminals. Keep the server and client on the same machine.

1. Start the server in the first terminal. The original wrapper tested CLI help before applying optional flags. Both archived cache snapshots explicitly report prefix caching enabled and zero cumulative hits. Preserve the observed setting, verify it at runtime and record the active scheduler settings.

```sh
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 127.0.0.1 --port 8000 --dtype bfloat16 \
  --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --enable-prefix-caching --enable-chunked-prefill \
  --max-num-batched-tokens 16384
```

2. Start an isolated Nginx instance in the second terminal. This config reproduces the original proxy directives with local PID and log paths. The HTTP routes differ in several directives, so a route comparison cannot isolate a single setting.

```sh
mkdir -p runs/proxy/logs
nginx -p "$PWD/runs/proxy/" -c "$PWD/nginx.conf" -t
nginx -p "$PWD/runs/proxy/" -c "$PWD/nginx.conf" -g 'daemon off;'
```

3. Check server health in the third terminal and run the first block. For the second block, stop only the foreground server you started, change the final budget from 16384 to 512, restart it, verify health and then run the second command group. Stop your foreground services when done.

```sh
curl -fsS http://127.0.0.1:8000/health
python -B vllm_stall_bench.py --mode live-vllm --trials 12 \
  --max-tokens 160 --long-prefill-words 8500 --long-prefill-concurrency 3 \
  --out-dir runs/budget-16384
```

```sh
curl -fsS http://127.0.0.1:8000/health
python -B vllm_stall_bench.py --mode live-vllm --trials 12 \
  --max-tokens 160 --long-prefill-words 8500 --long-prefill-concurrency 3 \
  --buffered-url none --unbuffered-url none --gzip-buffered-url none \
  --out-dir runs/budget-512
```

Each route gets a warm-up request. The solo phase rotates routes. The direct mixed phase runs three closed-loop workers with seeded synthetic 8,500-word inputs, up to four output tokens and an 80 ms delay after each response. Foreground traffic begins after 1.2 seconds. The worker completion counts span different intervals and do not measure normalized throughput. Run order, scheduling and load feedback can all affect the result.

## How to read the files

- `samples.csv` identifies the run by budget, route and trial. For successful requests, TTFT measures client time to first nonempty text. A pause is a gap strictly greater than 500 ms between visible bursts. Initial wait is separate. Percentiles use linear interpolation at (n − 1) × q. Compute each statistic per request, then take the median across requests. A failed read retains elapsed time to error and a category only. In fresh outputs, filter for HTTP 200, no error and visible text before calculating timing statistics.
- `histograms.csv` gives end-minus-start server counter deltas for the solo and mixed blocks. Bucket counts are cumulative. The mixed blocks include both foreground and background requests. Each queue sum is in seconds across all requests. Empty fields indicate that the statistic is outside the selected comparison. `cache.csv` contains final cumulative readings for each engine, including warm-up.
- `traces.csv` retains up to the first 25 local and 80 live burst observations for selected requests. Solo examples use the first successful trial. Mixed examples use the trial with the largest gap. Each row counts decoded pieces and UTF-8 bytes without storing text. The largest gap can lie outside the retained prefix.
- `verify.py` checks timing order, outcomes, trial sets, trace alignment and histogram totals. It reproduces aggregates from archived per-request measurements. The original gzip attempts are deliberately excluded from timing comparisons. HTTP chunk sizes must be removed before incremental decompression. The included transport test requires the first gzip frame to be processed before subsequent frames are sent.
- Fresh runs may generate environment details and metric labels. Review new files before sharing. Never upload the entire run directory by default.
