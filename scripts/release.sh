#!/usr/bin/env bash
# 模块：发布流水线
# 作用：环境检查 → seed → warehouse → 发 artifact → 切 current；失败可回滚指针。
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DT="${DT:-20261203}"
VERSION="${VERSION:-release-${DT}}"
PUBLISHED=0
OLD_CURRENT=""

usage() {
  cat <<'EOF'
Usage:
  scripts/release.sh [--dt YYYYMMDD] [--version VERSION]
  scripts/release.sh DT=YYYYMMDD VERSION=VERSION

Environment variables DT, VERSION, BUILD_ID and REC_EXPERIMENT_CONFIG are supported.
EOF
}

while (($#)); do
  case "$1" in
    --dt)
      DT="${2:?missing value for --dt}"
      shift 2
      ;;
    --version)
      VERSION="${2:?missing value for --version}"
      shift 2
      ;;
    DT=*)
      DT="${1#DT=}"
      shift
      ;;
    VERSION=*)
      VERSION="${1#VERSION=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! "$DT" =~ ^[0-9]{8}$ ]]; then
  echo "DT must be YYYYMMDD, got: $DT" >&2
  exit 2
fi
if [[ ! "$VERSION" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "Invalid VERSION: $VERSION" >&2
  exit 2
fi

if [[ -f artifacts/current ]]; then
  OLD_CURRENT="$(tr -d '[:space:]' < artifacts/current)"
fi

restore_on_error() {
  local exit_code=$?
  if [[ "$PUBLISHED" == "1" && -n "$OLD_CURRENT" ]]; then
    echo "Release verification failed; restoring current -> $OLD_CURRENT" >&2
    python3 - "$OLD_CURRENT" <<'PY'
import os
import sys
from pathlib import Path

target = sys.argv[1]
path = Path("artifacts/current")
temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
temporary.write_text(target + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
  fi
  exit "$exit_code"
}
trap restore_on_error ERR

echo "[1/7] Check runtime environment"
scripts/check_env.py

echo "[2/7] Generate deterministic seed"
python3 scripts/generate_seed.py

echo "[3/7] Verify seed contracts"
scripts/verify_contracts.py --scope seed

echo "[4/7] Run local warehouse DAG dt=$DT"
python3 offline/local_pipeline.py --dt "$DT"

echo "[5/7] Verify warehouse contracts"
scripts/verify_contracts.py --scope warehouse --dt "$DT"

echo "[6/7] Publish artifact version=$VERSION"
BUILD_ID="${BUILD_ID:-$VERSION}" \
  python3 nearline/publish_local.py \
  --version "$VERSION" \
  --dt "$DT" \
  --experiment-config "${REC_EXPERIMENT_CONFIG:-$ROOT/conf/local/exp_layers.yaml}"
PUBLISHED=1

echo "[7/7] Verify artifact contracts"
scripts/verify_contracts.py --scope artifacts

trap - ERR

CURRENT="$(tr -d '[:space:]' < artifacts/current)"
PREVIOUS="none"
if [[ -f artifacts/previous ]]; then
  PREVIOUS="$(tr -d '[:space:]' < artifacts/previous)"
fi

cat <<EOF

Release completed.
  dt:       $DT
  current:  $CURRENT
  previous: $PREVIOUS
  artifact: $ROOT/artifacts/$CURRENT
EOF
