# vLLM streaming stalls

[Read the benchmark on Silicon & AI Pulse](https://www.aisiliconpulse.com/2026/12/vllm-streaming-stalls-chunked-prefill-nginx.html) · [Reproduction notes](REPRODUCE.md) · [Request samples](samples.csv)

A 31 ms median gap can hide a two-second pause. On one NVIDIA A40, all 12 direct streams paused for more than 500 ms under concurrent long prompts at a 16,384-token batch budget. At 512, none of 12 crossed that threshold. The median wait for first text rose from 0.93 to 3.74 seconds.

![Two groups of bars compare the median longest pause and first text delay at both token budgets](comparison.svg)

## Recheck the numbers

Use Python 3.12 with the standard library from the repository root. These commands need no model, account or GPU.

```sh
python -B verify.py
python -B test_probe.py -v
python -B vllm_stall_bench.py --mode local-replay --trials 6 --out-dir runs/local-1
python -B verify.py --replay runs/local-1
```

The first command recalculates the published summaries from the supplied observations. The tests cover chunked HTTP, incremental gzip reads, incomplete responses and local-only endpoints. The replay takes about a minute and binds ephemeral loopback ports. Use a fresh output directory each time. Run `python -B verify.py --chart` to regenerate the plot.

## What changed under load?

Each budget had 12 direct 160-token requests with three long-prompt workers. The figures are medians of per-request statistics. The two runs lasted different lengths of time.

| Client measure | 16,384 | 512 |
|---|---:|---:|
| Median gap within each request | 30.705 ms | 87.14 ms |
| p99 gap within each request | 2,329.4 ms | 97.865 ms |
| Longest gap within each request | 2,334.75 ms | 98.245 ms |
| Time to first text | 928.375 ms | 3,741.72 ms |
| Time to complete | 64,356.835 ms | 17,786.605 ms |
| Requests with a gap above 500 ms | 12/12 | 0/12 |

The extra decimal places come from averaging the middle two observations. A visible burst may contain multiple text pieces. Server histograms cover the entire load phase, including background work. In the larger-budget mixed run, 2,475 of 3,546 engine inter-token observations were at or below 50 ms. That fraction cannot describe the foreground streams alone.

## Evidence and limits

- Both [final server snapshots](cache.csv) show prefix caching enabled with zero recorded hits. Reproducing the measured setup requires checking the running engine configuration. The original launch script passed the disable flag conditionally.
- [samples.csv](samples.csv) contains 18 simulated controls and 84 historical GPU attempts on 2026-12-20. **72 GPU attempts yielded usable client timings.** Across the 36 successful solo requests at 16,384 on the direct and two uncompressed Nginx paths, none had a gap above 500 ms.
- **All 12 historical gzip responses failed decoding.** They returned HTTP 200. Their median time to error was 4,482.355 ms. Only elapsed time to error is retained. First text, token counts and gap fields are blank. These observations cannot establish how Nginx flushed compressed output. The revised reader passed local transport fixtures. The live gzip route still needs a separate rerun.
- [histograms.csv](histograms.csv) contains four phase-level deltas. [traces.csv](traces.csv) contains nine truncated, numeric timing examples. They cannot reconstruct every raw stream. The dataset omits request and response content, unique endpoints, exact host times, machine identifiers, log text and raw metric labels.
- The local 4 KiB control deliberately batches writes. It differs from the Nginx proxy configuration. The live observations come from a single system, two sequential runs and a small sample. Set separate first-text and pause budgets before changing a production deployment.

The [probe](vllm_stall_bench.py) uses synthetic inputs. Its current HTTP reader handles chunk framing before gzip decoding, validates the SSE terminator and rejects incomplete compressed responses. Keep fresh outputs separate from the historical data. See the [MIT license](LICENSE).
