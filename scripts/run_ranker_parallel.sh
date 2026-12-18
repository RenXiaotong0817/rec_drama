#!/usr/bin/env bash
# 并行跑精排「门控(SENet) × backbone / 序列 / 组合」四个实验：
#   dcn+SE  ≈ SENet+DCN      hstu+SE ≈ SENet+HSTU
#   deepfm+SE ≈ FiBiNET 简化  combo+SE = SENet+HSTU+DCN+PLE
# 用法：bash scripts/run_ranker_parallel.sh
# 产物：data/experiments/kuairec/models/ranker/kr-<name>-20261208{,-metrics.json,.pt}，
#       日志在 data/experiments/kuairec/models/ranker/logs/
set -euo pipefail
cd "$(dirname "$0")/.."

KR=data/experiments/kuairec
OUT="$KR/models/ranker"
LOGS="$OUT/logs"
mkdir -p "$OUT" "$LOGS"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

JOBS=(
  "kr-dcn-se-20261208|dcn|--se"
  "kr-hstu-se-20261208|hstu|--se"
  "kr-deepfm-se-20261208|deepfm|--se"
  "kr-combo-se-20261208|combo|--se"
  "kr-epnet-se-20261208|epnet|--se"
  "kr-pepnet-se-20261208|pepnet|--se"
  "kr-din-se-20261208|din|--se"
)

pids=()
for job in "${JOBS[@]}"; do
  IFS='|' read -r version variant extra <<< "$job"
  python3 train/seq_ranker.py \
    --data-dir "$KR/seed_like" --warehouse-dir "$KR/warehouse" --dt 20261208 \
    --variant "$variant" $extra \
    --feature-dim 8192 --embed-dim 32 --history-dim 16 --experts 4 \
    --epochs 6 --batch-size 4096 --learning-rate 2e-3 --row-stride 4 \
    --out-dir "$OUT" --model-version "$version" \
    > "$LOGS/$version.log" 2>&1 &
  pids+=($!)
  echo "[start] $version (variant=$variant $extra)"
done

fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=1
done
echo "[all done] fail=$fail"

python3 - <<'PY'
import json
from pathlib import Path
out = Path("data/experiments/kuairec/models/ranker")
for name in ("kr-dcn-se-20261208", "kr-hstu-se-20261208", "kr-deepfm-se-20261208", "kr-combo-se-20261208", "kr-epnet-se-20261208", "kr-pepnet-se-20261208", "kr-din-se-20261208"):
    path = out / f"{name}-metrics.json"
    if not path.exists():
        print(name, "MISSING (看 logs/)")
        continue
    d = json.load(open(path))
    test = d.get("splits", {}).get("test", {}).get("tasks", {})
    print(
        d.get("model_type"), "params", d.get("params"),
        {k: (round(v["auc"], 4), round(v["gauc"], 4)) for k, v in test.items()},
        d.get("splits", {}).get("test", {}).get("diagnostics"),
    )
PY
