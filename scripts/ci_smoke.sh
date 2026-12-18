#!/usr/bin/env bash
# 模块：CI 端到端冒烟
# 作用：临时端口起服务，跑契约与推荐断言后退出并恢复指针。
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DT="${DT:-20261203}"
PORT="${SERVER_PORT:-18080}"
VERSION="${CI_VERSION:-ci-${DT}}"
BASE_URL="http://127.0.0.1:${PORT}"
LOG_FILE="${TMPDIR:-/tmp}/rec-system-ci-${PORT}-$$.log"
METRICS_FILE="${TMPDIR:-/tmp}/rec-system-ci-metrics-${PORT}-$$.json"
SERVER_PID=""
ORIGINAL_CURRENT=""
ORIGINAL_PREVIOUS=""
HAD_CURRENT=0
HAD_PREVIOUS=0

if [[ -f artifacts/current ]]; then
  HAD_CURRENT=1
  ORIGINAL_CURRENT="$(tr -d '[:space:]' < artifacts/current)"
fi
if [[ -f artifacts/previous ]]; then
  HAD_PREVIOUS=1
  ORIGINAL_PREVIOUS="$(tr -d '[:space:]' < artifacts/previous)"
fi

restore_pointers() {
  python3 - "$HAD_CURRENT" "$ORIGINAL_CURRENT" "$HAD_PREVIOUS" "$ORIGINAL_PREVIOUS" <<'PY'
import os
import sys
from pathlib import Path

artifacts = Path("artifacts")


def restore(name: str, existed: bool, value: str) -> None:
    path = artifacts / name
    if not existed:
        path.unlink(missing_ok=True)
        return
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value + "\n", encoding="utf-8")
    os.replace(temporary, path)


restore("current", sys.argv[1] == "1", sys.argv[2])
restore("previous", sys.argv[3] == "1", sys.argv[4])
PY
}

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in {1..20}; do
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        break
      fi
      sleep 0.25
    done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      kill -9 "$SERVER_PID" 2>/dev/null || true
    fi
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  restore_pointers
  if [[ "$exit_code" -ne 0 ]]; then
    echo >&2
    echo "CI smoke failed. Server log: $LOG_FILE" >&2
    if [[ -f "$LOG_FILE" ]]; then
      tail -n 100 "$LOG_FILE" >&2
    fi
  else
    rm -f "$LOG_FILE" "$METRICS_FILE"
  fi
  exit "$exit_code"
}
trap cleanup EXIT INT TERM

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || ((PORT < 1 || PORT > 65535)); then
  echo "Invalid SERVER_PORT: $PORT" >&2
  exit 2
fi

python3 - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    # SO_REUSEADDR still fails when another process is actively listening, but
    # ignores sockets left in TIME_WAIT so back-to-back CI runs on the same port
    # do not falsely report the port as unavailable.
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("127.0.0.1", port))
    except OSError as exc:
        raise SystemExit(f"Port {port} is unavailable: {exc}") from exc
print(f"Port {port} is available")
PY

echo "[1/6] Release validated artifact $VERSION"
scripts/release.sh --dt "$DT" --version "$VERSION"

echo "[2/6] Run Java tests"
if [[ -x "$ROOT/online/rec-server-java/gradlew" ]]; then
  "$ROOT/online/rec-server-java/gradlew" \
    --no-daemon \
    -p "$ROOT/online/rec-server-java" \
    test
else
  gradle --no-daemon -p "$ROOT/online/rec-server-java" test
fi

if [[ "${REC_TRAIN_MODEL:-1}" == "1" ]]; then
  echo "[2b/6] Train and publish the online rank model"
  MODEL_DIR="$ROOT/data/seed/models"
  MODEL_JSON="$MODEL_DIR/seed-online-$DT.json"
  RANK_MODEL_JSON="$MODEL_DIR/rank_model.json"
  python3 train/train_baseline.py \
    --data-dir "$ROOT/data/seed" \
    --warehouse-dir "$ROOT/data/warehouse" \
    --dt "$DT" \
    --model-version "seed-online-$DT" \
    --model-out "$MODEL_JSON" \
    --epochs 3 \
    --feature-dim 8192
  python3 train/export_rank_model.py \
    --model "$MODEL_JSON" \
    --warehouse-dir "$ROOT/data/warehouse" \
    --dt "$DT" \
    --out "$RANK_MODEL_JSON" \
    --serving-model-version "seed-online-$DT"
  DECISION_MODEL_JSON="$MODEL_DIR/decision_model.json"
  python3 train/train_decision.py \
    --dt "$DT" \
    --rank-model "$MODEL_JSON" \
    --out "$DECISION_MODEL_JSON" \
    --model-version "decision-$DT"
  python3 nearline/publish_local.py \
    --version "$VERSION" \
    --dt "$DT" \
    --rank-model "$RANK_MODEL_JSON" \
    --decision-model "$DECISION_MODEL_JSON" \
    --experiment-config "${REC_EXPERIMENT_CONFIG:-$ROOT/conf/local/exp_layers.yaml}"
  scripts/verify_contracts.py --scope artifacts
fi

echo "[3/6] Build rec-server distribution"
bash scripts/build.sh

echo "[4/6] Start rec-server on port $PORT"
env \
  SERVER_PORT="$PORT" \
  REC_DATA_DIR="$ROOT/data/seed" \
  REC_ARTIFACTS_DIR="$ROOT/artifacts" \
  REC_EXPERIMENT_CONFIG="$ROOT/conf/local/exp_layers.yaml" \
  "$ROOT/online/rec-server-java/build/install/rec-server/bin/rec-server" \
  --spring.config.additional-location="$ROOT/conf/local/" \
  >"$LOG_FILE" 2>&1 &
SERVER_PID=$!

READY=0
for _ in {1..60}; do
  if curl --fail --silent --max-time 2 "$BASE_URL/health" >/dev/null; then
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "rec-server exited before becoming healthy" >&2
    exit 1
  fi
  sleep 0.5
done
if [[ "$READY" != "1" ]]; then
  echo "rec-server did not become healthy within 30 seconds" >&2
  exit 1
fi

echo "[5/6] Run recommendation smoke checks"
SERVER_PORT="$PORT" bash scripts/smoke.sh

echo "[6/6] Verify metrics and active model version"
curl --fail --silent --max-time 5 "$BASE_URL/api/v1/metrics" >"$METRICS_FILE"
python3 - "$METRICS_FILE" "$VERSION" "$BASE_URL" "${REC_TRAIN_MODEL:-1}" <<'PY'
import json
import sys
import urllib.request
from pathlib import Path

metrics_path = Path(sys.argv[1])
expected_version = sys.argv[2]
base_url = sys.argv[3]
model_expected = sys.argv[4] == "1"

metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
assert isinstance(metrics, dict), "metrics response is not an object"
assert metrics, "metrics response is empty"

request = urllib.request.Request(
    f"{base_url}/api/v1/recommend",
    data=json.dumps(
        {
            "user_id": "ci-version-check",
            "channel": "feed",
            "device": "ci",
            "limit": 3,
            "debug": True,
        }
    ).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=5) as response:
    payload = json.load(response)

assert payload.get("model_version") == expected_version, (
    f"active model version {payload.get('model_version')} != {expected_version}"
)
assert payload.get("items"), "version-check recommendation returned no items"
assert payload.get("degrade_flag") is True, "unknown CI user should use fallback"
assert "user_profile_miss" in payload.get("degrade_reasons", []), payload
assert isinstance(payload.get("exp_buckets"), dict) and payload["exp_buckets"].get("rank_fusion"), payload
assert payload.get("artifact_role") in {"stable", "canary"}, payload

with urllib.request.urlopen(f"{base_url}/api/v1/version", timeout=5) as response:
    version_payload = json.load(response)
assert version_payload.get("rank_model_source"), version_payload
if model_expected:
    assert version_payload.get("rank_model_source") == "hashed_linear_model", version_payload
    assert version_payload.get("rank_model_fallback") is False, version_payload
    assert version_payload.get("rank_model_version"), version_payload
    assert version_payload.get("feature_store_source") == "artifact", version_payload
    assert version_payload.get("feature_store_fallback") is False, version_payload
    assert version_payload.get("feature_store_version"), version_payload
    assert version_payload.get("index_type") in {"hnsw", "brute"}, version_payload
    assert version_payload.get("index_fallback") is False, version_payload
    assert "stable_version" in version_payload, version_payload
    assert version_payload.get("canary_traffic", 0) == 0, version_payload
    assert version_payload.get("generative_ready") is True, version_payload
    assert version_payload.get("generative_source") in {"local_hash", "embedding_api"}, version_payload
    assert int(version_payload.get("generative_drama_count") or 0) > 0, version_payload
    assert version_payload.get("decision_model_ready") is True, version_payload
    assert version_payload.get("decision_model_source") == "learned_linear", version_payload
    assert version_payload.get("decision_model_fallback") is False, version_payload
    assert version_payload.get("decision_model_version"), version_payload

# Known seed user should get non-empty generative recall channel when debug is on.
request_known = urllib.request.Request(
    f"{base_url}/api/v1/recommend",
    data=json.dumps(
        {
            "user_id": "u0001",
            "channel": "feed",
            "device": "ci",
            "limit": 10,
            "debug": True,
        }
    ).encode("utf-8"),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request_known, timeout=5) as response:
    known_payload = json.load(response)
debug = known_payload.get("debug") or {}
recall_sizes = debug.get("recall_sizes") or {}
assert int(recall_sizes.get("generative") or 0) > 0, known_payload

with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as response:
    prom = response.read().decode("utf-8")
assert "rec_requests_total" in prom, prom[:500]
assert "rec_latency_ms_bucket" in prom, prom[:500]
assert "rec_artifact_info" in prom, prom[:500]

print(f"metrics keys: {sorted(metrics)}")
print(f"active model version: {payload['model_version']}")
print(f"rank model: {version_payload.get('rank_model_source')} "
      f"({version_payload.get('rank_model_version')})")
print(f"feature store: {version_payload.get('feature_store_source')} "
      f"({version_payload.get('feature_store_version')})")
print(f"vector index: {version_payload.get('index_type')} "
      f"({version_payload.get('vector_index_version')})")
print(f"exp_buckets: {payload.get('exp_buckets')} role={payload.get('artifact_role')}")
print(f"generative: {version_payload.get('generative_source')} "
      f"ready={version_payload.get('generative_ready')} "
      f"count={version_payload.get('generative_drama_count')} "
      f"recall={recall_sizes.get('generative')}")
print(f"decision: {version_payload.get('decision_model_source')} "
      f"ready={version_payload.get('decision_model_ready')} "
      f"version={version_payload.get('decision_model_version')} "
      f"label={version_payload.get('decision_model_train_label')}")
print("prometheus /metrics ok")
print("CI smoke checks passed")
PY

printf '\nCI completed successfully.\n'
printf '  version: %s\n' "$VERSION"
printf '  port:    %s\n' "$PORT"
printf '  pid:     %s (will be stopped automatically)\n' "$SERVER_PID"
