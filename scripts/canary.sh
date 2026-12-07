#!/usr/bin/env bash
# 模块：灰度控制
# 作用：set/status/promote/abort canary 版本与流量比例。
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  cat <<'EOF'
Usage:
  scripts/canary.sh status
  scripts/canary.sh set --version VERSION --traffic N
  scripts/canary.sh promote
  scripts/canary.sh abort
EOF
}

CMD="${1:-}"
if [[ -z "$CMD" ]]; then
  usage >&2
  exit 2
fi
shift || true

VERSION=""
TRAFFIC=""

while (($#)); do
  case "$1" in
    --version)
      VERSION="${2:?missing value for --version}"
      shift 2
      ;;
    --traffic)
      TRAFFIC="${2:?missing value for --traffic}"
      shift 2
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

atomic_write() {
  local path="$1"
  local value="$2"
  local tmp
  tmp="$(dirname "$path")/.$(basename "$path").$$.$RANDOM.tmp"
  printf '%s\n' "$value" >"$tmp"
  mv "$tmp" "$path"
}

read_pointer() {
  local path="$1"
  if [[ -f "$path" ]]; then
    tr -d '[:space:]' <"$path"
  else
    echo ""
  fi
}

case "$CMD" in
  status)
    python3 - <<'PY'
import json
from pathlib import Path

root = Path("artifacts")
current = (root / "current").read_text(encoding="utf-8").strip() if (root / "current").is_file() else ""
previous = (root / "previous").read_text(encoding="utf-8").strip() if (root / "previous").is_file() else ""
canary = (root / "canary").read_text(encoding="utf-8").strip() if (root / "canary").is_file() else ""
traffic_raw = (root / "canary_traffic").read_text(encoding="utf-8").strip() if (root / "canary_traffic").is_file() else "0"
try:
    traffic = int(traffic_raw or "0")
except ValueError:
    traffic = 0
print(json.dumps({
    "stable_version": current or None,
    "previous_version": previous or None,
    "canary_version": canary or None,
    "canary_traffic": traffic,
    "canary_dir_exists": bool(canary) and (root / canary).is_dir(),
}, ensure_ascii=False, indent=2))
PY
    ;;
  set)
    if [[ -z "$VERSION" ]]; then
      echo "--version is required" >&2
      exit 2
    fi
    if [[ -z "$TRAFFIC" ]]; then
      echo "--traffic is required" >&2
      exit 2
    fi
    if [[ ! "$VERSION" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
      echo "Invalid version: $VERSION" >&2
      exit 2
    fi
    if [[ ! -d "artifacts/$VERSION" ]]; then
      echo "Artifact version not found: artifacts/$VERSION" >&2
      exit 1
    fi
    if ! [[ "$TRAFFIC" =~ ^[0-9]+$ ]] || (( TRAFFIC > 100 )); then
      echo "traffic must be an integer 0-100" >&2
      exit 2
    fi
    mkdir -p artifacts
    atomic_write artifacts/canary "$VERSION"
    atomic_write artifacts/canary_traffic "$TRAFFIC"
    echo "canary set version=$VERSION traffic=$TRAFFIC"
    ;;
  promote)
    CANARY="$(read_pointer artifacts/canary)"
    if [[ -z "$CANARY" ]]; then
      echo "No canary pointer to promote." >&2
      exit 1
    fi
    if [[ ! -d "artifacts/$CANARY" ]]; then
      echo "Canary artifact missing: artifacts/$CANARY" >&2
      exit 1
    fi
    CURRENT="$(read_pointer artifacts/current)"
    if [[ -n "$CURRENT" && "$CURRENT" != "$CANARY" ]]; then
      atomic_write artifacts/previous "$CURRENT"
    fi
    atomic_write artifacts/current "$CANARY"
    rm -f artifacts/canary
    atomic_write artifacts/canary_traffic "0"
    echo "promoted canary=$CANARY -> current; traffic=0"
    ;;
  abort)
    rm -f artifacts/canary
    atomic_write artifacts/canary_traffic "0"
    echo "canary aborted; traffic=0"
    ;;
  *)
    echo "Unknown command: $CMD" >&2
    usage >&2
    exit 2
    ;;
esac
