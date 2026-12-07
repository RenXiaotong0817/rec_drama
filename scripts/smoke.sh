#!/usr/bin/env bash
# 模块：接口冒烟
# 作用：打 /health 与 /recommend，校验有结果、有 model_version、冷启可兜底。
set -euo pipefail

PORT="${SERVER_PORT:-8080}"
BASE="http://127.0.0.1:${PORT}"

echo "health:"
curl -fsS "$BASE/health" | python3 -m json.tool

echo
echo "recommend u0001:"
curl -fsS "$BASE/api/v1/recommend" \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u0001","channel":"feed","device":"ios","limit":10,"debug":true}' \
  | tee /tmp/rec-smoke-response.json \
  | python3 -m json.tool

python3 - <<'PY'
import json
from pathlib import Path

payload = json.loads(Path("/tmp/rec-smoke-response.json").read_text(encoding="utf-8"))
assert payload["items"], "recommendation returned no items"
assert payload["model_version"], "missing model_version"
assert payload["exp_bucket"], "missing exp_bucket"
assert payload["debug"]["recall_sizes"]["popular"] > 0, "popular recall did not run"
print("\nsmoke ok: items=%d model=%s bucket=%s degrade=%s" % (
    len(payload["items"]),
    payload["model_version"],
    payload["exp_bucket"],
    payload["degrade_flag"],
))
PY

echo
echo "cold user fallback:"
curl -fsS "$BASE/api/v1/recommend" \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"new_user_001","channel":"feed","limit":5,"debug":true}' \
  | python3 -c 'import json,sys; p=json.load(sys.stdin); assert p["items"], "cold user got empty"; print("cold ok: items=%d degrade=%s reasons=%s" % (len(p["items"]), p["degrade_flag"], p["degrade_reasons"]))'
