#!/usr/bin/env python3
"""三端实现（Java / Go / C++）响应一致性对拍。

对比 /api/v1/recommend 在固定请求矩阵下的输出，忽略 trace_id、耗时等天然不同的字段。
用法：
    python3 scripts/parity_check.py --java http://127.0.0.1:8080 --go http://127.0.0.1:8081 --cpp http://127.0.0.1:8082
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

VOLATILE_KEYS = {
    "trace_id",
    "latency_ms",
    "recall_max_latency_ms",
    "prerank_ms",
    "rank_ms",
    "rerank_ms",
    "checked_at",
    "data_loaded_at",
}


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def normalize(value):
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in sorted(value.items()) if k not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, float):
        return round(value, 4)
    return value


def diff(expected, actual, path="") -> list[str]:
    problems: list[str] = []
    if type(expected) is not type(actual) and not (
        isinstance(expected, (int, float)) and isinstance(actual, (int, float))
    ):
        return [f"{path or '/'}: type {type(expected).__name__} != {type(actual).__name__}"]
    if isinstance(expected, dict):
        for key in sorted(set(expected) | set(actual)):
            if key not in expected:
                problems.append(f"{path}/{key}: missing in baseline")
            elif key not in actual:
                problems.append(f"{path}/{key}: missing in candidate")
            else:
                problems.extend(diff(expected[key], actual[key], f"{path}/{key}"))
        return problems
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return [f"{path or '/'}: length {len(expected)} != {len(actual)}"]
        for index, (left, right) in enumerate(zip(expected, actual)):
            problems.extend(diff(left, right, f"{path}[{index}]"))
        return problems
    if isinstance(expected, float):
        if abs(expected - actual) > 1e-4:
            problems.append(f"{path or '/'}: {expected} != {actual}")
        return problems
    if expected != actual:
        problems.append(f"{path or '/'}: {expected!r} != {actual!r}")
    return problems


def build_requests() -> list[tuple[str, dict]]:
    cases: list[tuple[str, dict]] = []
    for user in ["u0001", "u0007", "u0042", "u0099", "u0300", "unknown-user"]:
        cases.append((f"feed/{user}", {"user_id": user, "channel": "feed", "limit": 10, "debug": True}))
    for channel in ["feed", "search", "detail"]:
        cases.append((f"{channel}/u0001", {"user_id": "u0001", "channel": channel, "limit": 5}))
    for limit in [1, 3, 10, 20, 50]:
        cases.append((f"limit{limit}", {"user_id": "u0003", "limit": limit, "channel": "feed"}))
    cases.append(("bad-request", {"channel": "feed"}))
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--java", default="http://127.0.0.1:8080")
    parser.add_argument("--go", default="http://127.0.0.1:8081")
    parser.add_argument("--cpp", default="http://127.0.0.1:8082")
    args = parser.parse_args()
    endpoints = {"go": args.go, "cpp": args.cpp}

    failures = 0
    for name, payload in build_requests():
        try:
            baseline = normalize(post(f"{args.java}/api/v1/recommend", payload))
        except urllib.error.HTTPError as error:
            baseline = normalize({"error_status": error.code})
        for target, base in endpoints.items():
            try:
                candidate = normalize(post(f"{base}/api/v1/recommend", payload))
            except urllib.error.HTTPError as error:
                candidate = normalize({"error_status": error.code})
            problems = diff(baseline, candidate) if isinstance(baseline, dict) else []
            if isinstance(baseline, dict) and "error_status" in baseline:
                problems = [] if baseline == candidate else [f"status mismatch: {baseline} != {candidate}"]
            if problems:
                failures += 1
                print(f"[DIFF] {name} java vs {target}")
                for problem in problems[:8]:
                    print(f"        {problem}")
            else:
                print(f"[ OK ] {name} java == {target}")

    for key in ["rank_model_source", "index_fallback", "feature_store_source", "rank_model_version"]:
        try:
            java_health = normalize(get(f"{args.java}/health")).get(key)
        except Exception:
            java_health = "unavailable"
        for target, base in endpoints.items():
            try:
                value = normalize(get(f"{base}/health")).get(key)
            except Exception:
                value = "unavailable"
            if java_health != value and java_health != "unavailable" and value != "unavailable":
                failures += 1
                print(f"[DIFF] health.{key}: java={java_health!r} {target}={value!r}")

    print()
    if failures:
        print(f"{failures} mismatch(es) found")
        return 1
    print("all three implementations agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
