#!/usr/bin/env python3
"""
模块：压测脚本
作用：对 /api/v1/recommend 做有界并发请求，输出延迟与成功率。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Result:
    latency_ms: float
    status: int | None
    ok: bool
    degraded: bool
    item_count: int
    error: str | None = None


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * quantile))))
    return ordered[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/api/v1/recommend")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--cold-ratio", type=float, default=0.1)
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fail-on-error", action="store_true")
    args = parser.parse_args()
    if args.requests <= 0 or args.concurrency <= 0 or args.timeout <= 0:
        parser.error("requests, concurrency and timeout must be positive")
    if args.limit <= 0:
        parser.error("limit must be positive")
    if not 0 <= args.cold_ratio <= 1:
        parser.error("cold-ratio must be between 0 and 1")
    if args.duration < 0:
        parser.error("duration cannot be negative")
    return args


def request_once(args: argparse.Namespace, sequence: int) -> Result:
    cold = ((sequence * 2654435761) % 10_000) / 10_000 < args.cold_ratio
    user_id = f"load-cold-{sequence}" if cold else f"u{sequence % 300 + 1:04d}"
    channel = ("feed", "search", "push", "topic")[sequence % 4]
    payload = json.dumps(
        {
            "user_id": user_id,
            "channel": channel,
            "device": "load-test",
            "limit": args.limit,
            "debug": False,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        args.url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
            status = response.status
        item_count = len(body.get("items", []))
        ok = status == 200 and bool(body.get("items"))
        error = None if ok else "empty items or unexpected status"
        return Result(
            latency_ms=(time.perf_counter() - start) * 1000,
            status=status,
            ok=ok,
            degraded=bool(body.get("degrade_flag")),
            item_count=item_count,
            error=error,
        )
    except (OSError, ValueError, urllib.error.HTTPError) as exc:
        return Result(
            latency_ms=(time.perf_counter() - start) * 1000,
            status=getattr(exc, "code", None),
            ok=False,
            degraded=False,
            item_count=0,
            error=f"{type(exc).__name__}: {exc}",
        )


def build_report(args: argparse.Namespace, results: list[Result], elapsed: float) -> dict[str, Any]:
    latencies = [result.latency_ms for result in results]
    errors = [result for result in results if not result.ok]
    return {
        "url": args.url,
        "requests": len(results),
        "concurrency": args.concurrency,
        "timeout_seconds": args.timeout,
        "cold_ratio": args.cold_ratio,
        "elapsed_seconds": round(elapsed, 6),
        "throughput_rps": round(len(results) / elapsed, 3) if elapsed else 0.0,
        "success_rate": round((len(results) - len(errors)) / len(results), 6) if results else 0.0,
        "error_count": len(errors),
        "degraded_count": sum(result.degraded for result in results),
        "non_empty_count": sum(result.item_count > 0 for result in results),
        "latency_ms": {
            "min": round(min(latencies), 3) if latencies else 0.0,
            "avg": round(statistics.fmean(latencies), 3) if latencies else 0.0,
            "p50": round(percentile(latencies, 0.50), 3),
            "p95": round(percentile(latencies, 0.95), 3),
            "p99": round(percentile(latencies, 0.99), 3),
            "max": round(max(latencies), 3) if latencies else 0.0,
        },
        "errors": [result.error for result in errors[:10]],
    }


def main() -> int:
    args = parse_args()
    deadline = time.monotonic() + args.duration if args.duration else None
    sequence_lock = threading.Lock()
    sequence = 0

    def next_sequence() -> int:
        nonlocal sequence
        with sequence_lock:
            value = sequence
            sequence += 1
            return value

    results: list[Result] = []
    started = time.perf_counter()
    submitted = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        active = set()
        while submitted < args.requests and len(active) < args.concurrency:
            if deadline is not None and time.monotonic() >= deadline:
                break
            active.add(executor.submit(request_once, args, next_sequence()))
            submitted += 1

        while active:
            completed = next(as_completed(active))
            active.remove(completed)
            results.append(completed.result())
            if submitted < args.requests and (deadline is None or time.monotonic() < deadline):
                active.add(executor.submit(request_once, args, next_sequence()))
                submitted += 1
    elapsed = time.perf_counter() - started

    report = build_report(args, results, elapsed)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"report written: {args.output}")

    if args.fail_on_error and report["error_count"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
