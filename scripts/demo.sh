#!/usr/bin/env bash
# 模块：一键演示
# 作用：seed → pipeline → publish → build → 前台启动 rec-server。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DT="${DT:-20261203}"
PORT="${SERVER_PORT:-8080}"

echo "[1/5] generate seed"
python3 scripts/generate_seed.py

echo "[2/5] run local warehouse DAG"
python3 offline/local_pipeline.py --dt "$DT"

echo "[3/5] publish local artifact version"
python3 nearline/publish_local.py --version "demo-${DT}"

echo "[4/5] build rec-server"
bash "$ROOT/scripts/build.sh"

echo "[5/5] start rec-server on :$PORT"
echo "  health:    curl http://127.0.0.1:$PORT/health"
echo "  recommend: curl -s http://127.0.0.1:$PORT/api/v1/recommend \\"
echo "               -H 'Content-Type: application/json' \\"
echo "               -d '{\"user_id\":\"u0001\",\"channel\":\"feed\",\"limit\":10,\"debug\":true}'"
echo

exec env SERVER_PORT="$PORT" \
  REC_DATA_DIR="$ROOT/data/seed" \
  REC_ARTIFACTS_DIR="$ROOT/artifacts" \
  REC_EXPERIMENT_CONFIG="$ROOT/conf/local/exp_layers.yaml" \
  "$ROOT/online/rec-server-java/build/install/rec-server/bin/rec-server" \
  --spring.config.additional-location="$ROOT/conf/local/"
