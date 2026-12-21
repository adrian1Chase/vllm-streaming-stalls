#!/usr/bin/env python3
"""
vllm_stall_bench.py — Reproducible SSE Streaming Stall Benchmark for vLLM & Reverse Proxies.

Measures why client-visible streaming stalls (>500 ms freezes) occur even when
average token speed (mean TPOT / end-to-end ms per token) looks healthy.

Zero external dependencies (Python 3.9+ standard library only).
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import math
import os
import platform
import random
import socket
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import zlib
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple


STALL_THRESHOLD_MS = 500.0  # Illustrative human-perceptible freeze threshold


@dataclass
class StreamSample:
    phase: str
    trial: int
    endpoint: str
    status_code: int
    content_encoding: str
    error: str
    prompt_chars: int
    prompt_tokens: int
    completion_tokens: int
    non_empty_chunks: int
    tokens_per_chunk: float
    ttft_ms: float
    total_ms: float
    decode_window_ms: float
    e2e_ms_per_token: float
    mean_tpot_ms: float
    mean_chunk_gap_ms: float
    p50_chunk_gap_ms: float
    p95_chunk_gap_ms: float
    p99_chunk_gap_ms: float
    max_stall_ms: float
    stalls_over_250ms: int
    stalls_over_500ms: int
    had_stall_over_500ms: int


def percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def validate_url(url):
    parsed = urllib.parse.urlparse(url)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or
            parsed.username is not None or parsed.password is not None or
            parsed.query or parsed.fragment or parsed.params or
            parsed.path not in ("/v1/completions", "/metrics")):
        raise ValueError("Use a loopback HTTP endpoint without credentials or query parameters")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


local_http = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def measure_sse_request(
    url: str,
    payload: Dict[str, Any],
    phase: str,
    trial: int,
    accept_gzip: bool = True,
    timeout_s: float = 180.0,
) -> Tuple[StreamSample, List[Tuple[int, float, int, int]]]:
    """
    Time decoded SSE content on the client using de-framed HTTP reads.
    Each trace point counts content pieces, which can differ from tokenizer tokens.
    """
    parsed = urllib.parse.urlparse(url)
    validate_url(url)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query

    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Cache-Control": "no-cache",
        "Connection": "close",
    }
    if accept_gzip:
        headers["Accept-Encoding"] = "gzip"

    t_start_ns = time.perf_counter_ns()
    burst_times_ns: List[int] = []
    chunk_trace: List[Tuple[int, float, int, int]] = []
    prompt_tokens = 0
    completion_tokens = 0
    emitted_pieces = 0
    status_code = 0
    content_encoding = "identity"
    error_msg = ""

    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        conn.request("POST", path, body=body_bytes, headers=headers)
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        resp = conn.getresponse()
        status_code = resp.status
        content_encoding = (resp.getheader("Content-Encoding") or "identity").lower()

        if status_code != 200:
            error_msg = f"HTTP_{status_code}"
        else:
            is_gzip = "gzip" in content_encoding
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS) if is_gzip else None
            pending_buf = b""
            done_seen = False

            while not done_seen:
                # HTTPResponse handles transfer framing. A single read does not
                # wait for 4 KiB of compressed data to accumulate.
                raw_chunk = resp.read1(16384)
                t_now_ns = time.perf_counter_ns()

                if not raw_chunk:
                    raise ValueError("Missing DONE frame")
                pending_buf += decomp.decompress(raw_chunk) if is_gzip else raw_chunk

                lines = pending_buf.split(b"\n")
                pending_buf = lines.pop()

                burst_tokens = 0
                burst_bytes = 0

                for raw_line in lines:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        done_seen = True
                        break
                    obj = json.loads(data_str)

                    if isinstance(obj.get("usage"), dict) and obj["usage"]:
                        u = obj["usage"]
                        prompt_tokens = int(u.get("prompt_tokens") or prompt_tokens)
                        completion_tokens = int(u.get("completion_tokens") or completion_tokens)

                    text_piece = ""
                    choices = obj.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        if "text" in c0 and c0["text"]:
                            text_piece = str(c0["text"])
                        elif isinstance(c0.get("delta"), dict) and c0["delta"].get("content"):
                            text_piece = str(c0["delta"]["content"])

                    if text_piece:
                        emitted_pieces += 1
                        burst_tokens += 1
                        burst_bytes += len(text_piece.encode("utf-8"))

                if burst_tokens > 0:
                    # Merge sub-0.25ms back-to-back socket reads from the same flush into one visible burst
                    if burst_times_ns and (t_now_ns - burst_times_ns[-1]) < 250_000:
                        p_idx, p_ms, p_toks, p_bytes = chunk_trace[-1]
                        chunk_trace[-1] = (p_idx, p_ms, p_toks + burst_tokens, p_bytes + burst_bytes)
                    else:
                        burst_times_ns.append(t_now_ns)
                        elapsed_ms = (t_now_ns - t_start_ns) / 1_000_000.0
                        chunk_trace.append(
                            (len(burst_times_ns), round(elapsed_ms, 3), burst_tokens, burst_bytes)
                        )
            if is_gzip:
                while not decomp.eof:
                    more = resp.read1(16384)
                    if not more:
                        raise ValueError("Truncated gzip")
                    decomp.decompress(more)
            if not burst_times_ns:
                raise ValueError("No content")
            if not completion_tokens:
                raise ValueError("No completion usage")
    except Exception as exc:
        error_msg = type(exc).__name__
    finally:
        conn.close()

    t_end_ns = time.perf_counter_ns()
    total_ms = (t_end_ns - t_start_ns) / 1_000_000.0

    if burst_times_ns:
        ttft_ms = (burst_times_ns[0] - t_start_ns) / 1_000_000.0
        decode_window_ms = (burst_times_ns[-1] - burst_times_ns[0]) / 1_000_000.0
    else:
        ttft_ms = 0.0  # unavailable on failures, excluded below
        decode_window_ms = 0.0

    gaps_ms: List[float] = []
    for i in range(1, len(burst_times_ns)):
        gaps_ms.append((burst_times_ns[i] - burst_times_ns[i - 1]) / 1_000_000.0)
    sorted_gaps = sorted(gaps_ms)

    non_empty_chunks = len(burst_times_ns)
    tokens_per_chunk = (completion_tokens / non_empty_chunks) if non_empty_chunks > 0 else 0.0
    e2e_ms_per_token = (total_ms / completion_tokens) if completion_tokens > 0 else 0.0
    mean_tpot_ms = (
        decode_window_ms / max(completion_tokens - 1, 1)
        if completion_tokens > 1
        else 0.0
    )
    mean_gap = statistics.mean(gaps_ms) if gaps_ms else 0.0
    max_stall = max(gaps_ms) if gaps_ms else 0.0
    stalls_250 = sum(1 for g in gaps_ms if g > 250.0)
    stalls_500 = sum(1 for g in gaps_ms if g > STALL_THRESHOLD_MS)

    prompt_val = payload.get("prompt") or ""
    prompt_chars = len(prompt_val) if isinstance(prompt_val, str) else len(json.dumps(prompt_val))

    sample = StreamSample(
        phase=phase,
        trial=trial,
        endpoint=phase,  # never serialize endpoints
        status_code=status_code,
        content_encoding=content_encoding,
        error=error_msg,
        prompt_chars=prompt_chars,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        non_empty_chunks=non_empty_chunks,
        tokens_per_chunk=round(tokens_per_chunk, 3),
        ttft_ms=round(ttft_ms, 2),
        total_ms=round(total_ms, 2),
        decode_window_ms=round(decode_window_ms, 2),
        e2e_ms_per_token=round(e2e_ms_per_token, 2),
        mean_tpot_ms=round(mean_tpot_ms, 2),
        mean_chunk_gap_ms=round(mean_gap, 2),
        p50_chunk_gap_ms=round(percentile(sorted_gaps, 0.50), 2),
        p95_chunk_gap_ms=round(percentile(sorted_gaps, 0.95), 2),
        p99_chunk_gap_ms=round(percentile(sorted_gaps, 0.99), 2),
        max_stall_ms=round(max_stall, 2),
        stalls_over_250ms=stalls_250,
        stalls_over_500ms=stalls_500,
        had_stall_over_500ms=1 if stalls_500 > 0 else 0,
    )
    return sample, chunk_trace


def summarize_phase(samples: List[StreamSample]) -> Dict[str, Any]:
    ok = [s for s in samples if s.status_code == 200 and not s.error and s.non_empty_chunks >= 1]
    n_total = len(samples)
    n_ok = len(ok)
    if not ok:
        return {"total_requests": n_total, "ok_requests": 0, "errors": n_total}

    ttfts = sorted(s.ttft_ms for s in ok)
    totals = sorted(s.total_ms for s in ok)
    e2e_per_tok = sorted(s.e2e_ms_per_token for s in ok)
    tpots = sorted(s.mean_tpot_ms for s in ok)
    # Note: If an entire response is buffered into 1 single end-of-stream flush,
    # the user waited ttft_ms (~total_ms) staring at a blank screen! Capture effective_max_freeze_ms
    # alongside inter-chunk max_stall_ms so 1-burst full-response buffering isn't masked as 0ms gap!
    inter_chunk_stalls = sorted(s.max_stall_ms for s in ok)
    effective_freezes = sorted(max(s.max_stall_ms, s.ttft_ms if s.non_empty_chunks <= 2 else 0.0) for s in ok)
    p99_gaps = sorted(s.p99_chunk_gap_ms for s in ok)
    tpc = [s.tokens_per_chunk for s in ok]
    chunks_cnt = [s.non_empty_chunks for s in ok]
    stall_500_reqs = sum(
        1 for s in ok if s.had_stall_over_500ms or (s.non_empty_chunks <= 2 and s.ttft_ms > STALL_THRESHOLD_MS)
    )
    stall_250_reqs = sum(
        1 for s in ok if s.stalls_over_250ms > 0 or (s.non_empty_chunks <= 2 and s.ttft_ms > 250.0)
    )

    return {
        "total_requests": n_total,
        "ok_requests": n_ok,
        "errors": n_total - n_ok,
        "content_encodings": sorted(list({s.content_encoding for s in ok})),
        "median_ttft_ms": round(percentile(ttfts, 0.50), 2),
        "p95_ttft_ms": round(percentile(ttfts, 0.95), 2),
        "median_total_ms": round(percentile(totals, 0.50), 2),
        "median_e2e_ms_per_token": round(percentile(e2e_per_tok, 0.50), 2),
        "median_mean_tpot_ms": round(percentile(tpots, 0.50), 2),
        "mean_visible_bursts": round(statistics.mean(chunks_cnt), 2),
        "mean_tokens_per_visible_burst": round(statistics.mean(tpc), 2),
        "median_p99_chunk_gap_ms": round(percentile(p99_gaps, 0.50), 2),
        "median_inter_chunk_max_stall_ms": round(percentile(inter_chunk_stalls, 0.50), 2),
        "p95_inter_chunk_max_stall_ms": round(percentile(inter_chunk_stalls, 0.95), 2),
        "worst_inter_chunk_max_stall_ms": round(max(inter_chunk_stalls), 2),
        "median_effective_max_freeze_ms": round(percentile(effective_freezes, 0.50), 2),
        "worst_effective_max_freeze_ms": round(max(effective_freezes), 2),
        "requests_with_stall_over_250ms": stall_250_reqs,
        "pct_requests_with_stall_over_250ms": round(100.0 * stall_250_reqs / n_ok, 1),
        "requests_with_stall_over_500ms": stall_500_reqs,
        "pct_requests_with_stall_over_500ms": round(100.0 * stall_500_reqs / n_ok, 1),
    }


def run_local_replay(out_dir: str, trials: int = 8) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    n_tokens = 101
    interval_s = 0.030

    class MockUpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

            t0 = time.perf_counter()
            for i in range(n_tokens):
                if i > 0:
                    target = t0 + i * interval_s
                    rem = target - time.perf_counter()
                    if rem > 0:
                        time.sleep(rem)
                evt = {
                    "id": f"mock-{i}",
                    "object": "text_completion",
                    "choices": [{"text": f" tok{i:03d}", "index": 0, "finish_reason": None}],
                }
                if i == n_tokens - 1:
                    evt["usage"] = {"prompt_tokens": 64, "completion_tokens": n_tokens}
                frame = f"data: {json.dumps(evt)}\n\n".encode("utf-8")
                self.wfile.write(frame)
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    upstream_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstreamHandler)
    up_port = upstream_srv.server_address[1]

    def make_proxy_handler(buffer_bytes: int):
        class ProxyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req_body = self.rfile.read(length) if length else b"{}"
                conn = http.client.HTTPConnection("127.0.0.1", up_port, timeout=60)
                conn.request(
                    "POST",
                    self.path,
                    body=req_body,
                    headers={"Content-Type": "application/json", "Connection": "close"},
                )
                up_resp = conn.getresponse()
                self.send_response(up_resp.status)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

                buf = bytearray()
                while True:
                    line = up_resp.readline()
                    if not line:
                        break
                    if buffer_bytes <= 0:
                        self.wfile.write(line)
                        self.wfile.flush()
                    else:
                        buf.extend(line)
                        if len(buf) >= buffer_bytes:
                            self.wfile.write(bytes(buf))
                            self.wfile.flush()
                            buf.clear()
                if buf:
                    self.wfile.write(bytes(buf))
                    self.wfile.flush()
                conn.close()

        return ProxyHandler

    unbuf_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_proxy_handler(0))
    buf4k_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_proxy_handler(4096))

    for srv in (upstream_srv, unbuf_srv, buf4k_srv):
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

    samples: List[StreamSample] = []
    traces: Dict[str, List[Tuple[int, float, int, int]]] = {}
    payload = {"model": "mock-sse-replay", "prompt": "Replay control", "stream": True}

    endpoints = [
        ("local_direct", f"http://127.0.0.1:{up_port}/v1/completions"),
        ("local_proxy_unbuffered", f"http://127.0.0.1:{unbuf_srv.server_address[1]}/v1/completions"),
        ("local_proxy_4k_buffered", f"http://127.0.0.1:{buf4k_srv.server_address[1]}/v1/completions"),
    ]

    try:
        for t_idx in range(1, trials + 1):
            for phase_name, url in endpoints:
                s, tr = measure_sse_request(url, payload, phase=phase_name, trial=t_idx)
                samples.append(s)
                if phase_name not in traces:
                    traces[phase_name] = tr
    finally:
        for srv in (upstream_srv, unbuf_srv, buf4k_srv):
            srv.shutdown()
            srv.server_close()

    write_samples_csv(os.path.join(out_dir, "local_replay_samples.csv"), samples)
    summary = {
        "mode": "local-replay",
        "stall_threshold_ms_illustrative": STALL_THRESHOLD_MS,
        "upstream_tokens": n_tokens,
        "upstream_interval_ms": interval_s * 1000.0,
        "phases": {
            name: summarize_phase([s for s in samples if s.phase == name])
            for name, _ in endpoints
        },
        "first_trial_burst_traces": {
            k: [
                {"burst_idx": b[0], "elapsed_ms": b[1], "pieces": b[2], "bytes": b[3]}
                for b in v[:25]
            ]
            for k, v in traces.items()
        },
    }
    with open(os.path.join(out_dir, "local_replay_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def scrape_vllm_metrics(metrics_url: str) -> Dict[str, float]:
    validate_url(metrics_url)
    out: Dict[str, float] = {}
    keep_prefixes = (
        "vllm:time_to_first_token_seconds",
        "vllm:time_per_output_token_seconds",
        "vllm:inter_token_latency_seconds",
        "vllm:request_prefill_time_seconds",
        "vllm:request_decode_time_seconds",
        "vllm:request_queue_time_seconds",
        "vllm:num_preemptions",
        "vllm:prefix_cache_hits",
        "vllm:prefix_cache_queries",
    )
    try:
        with local_http.open(metrics_url, timeout=10) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "_created" in line:
                continue
            if any(line.startswith(p) for p in keep_prefixes):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        out[parts[0]] = float(parts[-1])
                    except ValueError:
                        pass
    except Exception:
        out["__scrape_error__"] = -1.0
    return out


def diff_metrics(before: Dict[str, float], after: Dict[str, float]) -> Dict[str, float]:
    if "__scrape_error__" in before or "__scrape_error__" in after:
        return {"__scrape_error__": -1.0}
    deltas: Dict[str, float] = {}
    for k, v_after in after.items():
        if k.startswith("__"):
            continue
        v_before = before.get(k, 0.0)
        d = v_after - v_before
        if abs(d) > 1e-9:
            deltas[k] = round(d, 6)
    return deltas


def collect_sanitized_env() -> Dict[str, str]:
    def run_cmd(cmd: List[str]) -> str:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if r.returncode:
                return "unavailable"
            return (r.stdout.strip() or r.stderr.strip()).splitlines()[0] if (r.stdout or r.stderr) else ""
        except Exception as exc:
            return "unavailable"

    gpu_info = run_cmd([
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total,power.limit",
        "--format=csv,noheader",
    ])
    vllm_ver = run_cmd(["python3", "-c", "import vllm; print(vllm.__version__)"])
    nginx_ver = run_cmd(["nginx", "-v"])
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os_kernel": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "gpu": gpu_info,
        "vllm_version": vllm_ver,
        "nginx_version": nginx_ver,
        "clock_source": "time.perf_counter_ns (monotonic)",
    }


def build_long_prefill_prompt(seed_id: int, approx_words: int = 8500) -> str:
    rng = random.Random(10000 + seed_id)
    vocab = [
        "async", "def", "dispatch", "replica", "kv_block", "scheduler", "timeout",
        "latency", "queue", "prefill", "decode", "tensor", "stream", "buffer",
        "gateway", "flush", "metric", "counter", "histogram", "batch", "token",
    ]
    body = " ".join(rng.choice(vocab) for _ in range(approx_words))
    return f"NONCE_{seed_id}_{rng.randint(10**8, 10**9)}\nAnalyze trace:\n{body}\nSummary in 16 words:"


def run_live_vllm(
    out_dir: str,
    model: str,
    direct_url: str,
    buffered_url: Optional[str],
    gzip_buffered_url: Optional[str],
    unbuffered_url: Optional[str],
    metrics_url: str,
    trials: int,
    max_tokens: int,
    long_prefill_words: int,
    long_prefill_concurrency: int,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    for endpoint in [direct_url, buffered_url, gzip_buffered_url, unbuffered_url, metrics_url]:
        if endpoint:
            validate_url(endpoint)
    env_info = collect_sanitized_env()

    short_prompts = [
        (
            f"Case #{i}: Write a concise technical runbook explaining how to diagnose mid-stream "
            f"stalls in an HTTP Server-Sent Events LLM deployment across reverse proxies, "
            f"response compression buffers, queueing delays, and chunked prefill scheduling."
        )
        for i in range(trials + 4)
    ]

    warmup_payload = {
        "model": model,
        "prompt": short_prompts[0],
        "max_tokens": 48,
        "ignore_eos": True,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    for u in [direct_url, buffered_url, gzip_buffered_url, unbuffered_url]:
        if u:
            _ = measure_sse_request(u, warmup_payload, phase="warmup", trial=0)

    all_samples: List[StreamSample] = []
    sample_traces: Dict[str, List[Tuple[int, float, int, int]]] = {}
    phase_metrics_deltas: Dict[str, Dict[str, float]] = {}

    solo_routes: List[Tuple[str, str]] = [("direct_solo", direct_url)]
    if buffered_url:
        solo_routes.append(("nginx_4k_buffered_solo", buffered_url))
    if gzip_buffered_url:
        solo_routes.append(("nginx_gzip_buffered_solo", gzip_buffered_url))
    if unbuffered_url:
        solo_routes.append(("nginx_unbuffered_solo", unbuffered_url))

    m_before_solo = scrape_vllm_metrics(metrics_url)
    for t_idx in range(1, trials + 1):
        rotated = solo_routes[t_idx % len(solo_routes):] + solo_routes[:t_idx % len(solo_routes)]
        for phase_name, endpoint_url in rotated:
            payload = {
                "model": model,
                "prompt": short_prompts[t_idx],
                "max_tokens": max_tokens,
                "ignore_eos": True,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            s, tr = measure_sse_request(endpoint_url, payload, phase=phase_name, trial=t_idx)
            all_samples.append(s)
            if phase_name not in sample_traces and not s.error:
                sample_traces[phase_name] = tr
    m_after_solo = scrape_vllm_metrics(metrics_url)
    phase_metrics_deltas["solo_interleaved_block"] = diff_metrics(m_before_solo, m_after_solo)

    # Phase: Direct connection under concurrent Long-Prompt Prefill Contention
    stop_bg = threading.Event()
    bg_stats = {"sent": 0, "errors": 0}
    bg_lock = threading.Lock()

    def prefill_injector(worker_id: int) -> None:
        seq = worker_id * 1000
        while not stop_bg.is_set():
            seq += 1
            lp = build_long_prefill_prompt(seq, approx_words=long_prefill_words)
            bg_payload = {
                "model": model,
                "prompt": lp,
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": False,
            }
            try:
                req = urllib.request.Request(
                    direct_url,
                    data=json.dumps(bg_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with local_http.open(req, timeout=180) as r:
                    _ = r.read()
                with bg_lock:
                    bg_stats["sent"] += 1
            except Exception:
                with bg_lock:
                    bg_stats["errors"] += 1
            time.sleep(0.08)

    m_before_mixed = scrape_vllm_metrics(metrics_url)
    workers = [
        threading.Thread(target=prefill_injector, args=(w,), daemon=True)
        for w in range(1, long_prefill_concurrency + 1)
    ]
    for w in workers:
        w.start()
    time.sleep(1.2)

    best_mixed_stall = -1.0
    try:
        for t_idx in range(1, trials + 1):
            payload = {
                "model": model,
                "prompt": short_prompts[t_idx],
                "max_tokens": max_tokens,
                "ignore_eos": True,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            s, tr = measure_sse_request(
                direct_url,
                payload,
                phase="direct_mixed_long_prefill",
                trial=t_idx,
            )
            all_samples.append(s)
            if not s.error and s.max_stall_ms > best_mixed_stall:
                best_mixed_stall = s.max_stall_ms
                sample_traces["direct_mixed_long_prefill"] = tr
    finally:
        stop_bg.set()
        for w in workers:
            w.join(timeout=15.0)

    m_after_mixed = scrape_vllm_metrics(metrics_url)
    phase_metrics_deltas["direct_mixed_long_prefill"] = diff_metrics(m_before_mixed, m_after_mixed)

    write_samples_csv(os.path.join(out_dir, "live_vllm_samples.csv"), all_samples)
    with open(os.path.join(out_dir, "representative_burst_traces.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                k: [
                    {"burst_idx": b[0], "elapsed_ms": b[1], "pieces": b[2], "bytes": b[3]}
                    for b in v[:80]
                ]
                for k, v in sample_traces.items()
            },
            f,
            indent=2,
        )

    phase_names = [name for name, _ in solo_routes] + ["direct_mixed_long_prefill"]
    summary = {
        "mode": "live-vllm",
        "environment": env_info,
        "config": {
            "model": model,
            "trials_per_phase": trials,
            "max_tokens": max_tokens,
            "long_prefill_approx_words": long_prefill_words,
            "long_prefill_concurrency": long_prefill_concurrency,
            "stall_threshold_ms_illustrative": STALL_THRESHOLD_MS,
        },
        "background_prefill_injector": bg_stats,
        "phases": {
            p: summarize_phase([s for s in all_samples if s.phase == p])
            for p in phase_names
        },
        "prometheus_metric_deltas": phase_metrics_deltas,
    }
    with open(os.path.join(out_dir, "live_vllm_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def write_samples_csv(path: str, samples: List[StreamSample]) -> None:
    if not samples:
        return
    fieldnames = list(asdict(samples[0]).keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in samples:
            writer.writerow(asdict(s))


def main() -> None:
    parser = argparse.ArgumentParser(description="vLLM SSE Streaming Stall Benchmark")
    parser.add_argument("--mode", choices=["local-replay", "live-vllm"], required=True)
    parser.add_argument("--out-dir", default="./runs/first")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--direct-url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--buffered-url", default="http://127.0.0.1:8080/v1/completions")
    parser.add_argument("--gzip-buffered-url", default="http://127.0.0.1:8082/v1/completions")
    parser.add_argument("--unbuffered-url", default="http://127.0.0.1:8083/v1/completions")
    parser.add_argument("--metrics-url", default="http://127.0.0.1:8000/metrics")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--long-prefill-words", type=int, default=8500)
    parser.add_argument("--long-prefill-concurrency", type=int, default=3)
    args = parser.parse_args()

    if not (1 <= args.trials <= 100 and 1 <= args.long_prefill_concurrency <= 8):
        parser.error("Set trials between 1 and 100 and worker count between 1 and 8")
    if os.path.exists(args.out_dir) and os.listdir(args.out_dir):
        parser.error("Choose a new or empty output directory")
    if args.mode == "local-replay":
        res = run_local_replay(args.out_dir, trials=args.trials)
    else:
        buf_u = None if args.buffered_url == "none" else args.buffered_url
        gz_u = None if args.gzip_buffered_url == "none" else args.gzip_buffered_url
        unbuf_u = None if args.unbuffered_url == "none" else args.unbuffered_url
        res = run_live_vllm(
            out_dir=args.out_dir,
            model=args.model,
            direct_url=args.direct_url,
            buffered_url=buf_u,
            gzip_buffered_url=gz_u,
            unbuffered_url=unbuf_u,
            metrics_url=args.metrics_url,
            trials=args.trials,
            max_tokens=args.max_tokens,
            long_prefill_words=args.long_prefill_words,
            long_prefill_concurrency=args.long_prefill_concurrency,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
