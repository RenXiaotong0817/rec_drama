#!/usr/bin/env bash
# 模块：回滚
# 作用：把 artifacts/current 指回 previous（或指定 version）。
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TARGET=""

usage() {
  cat <<'EOF'
Usage:
  scripts/rollback.sh
  scripts/rollback.sh --version VERSION

Without --version, the target is read from artifacts/previous.
EOF
}

while (($#)); do
  case "$1" in
    --version)
      TARGET="${2:?missing value for --version}"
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

if [[ -z "$TARGET" ]]; then
  if [[ ! -f artifacts/previous ]]; then
    echo "No artifacts/previous pointer exists." >&2
    exit 1
  fi
  TARGET="$(tr -d '[:space:]' < artifacts/previous)"
fi

if [[ ! "$TARGET" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "Invalid rollback target: $TARGET" >&2
  exit 2
fi

OLD_CURRENT=""
if [[ -f artifacts/current ]]; then
  OLD_CURRENT="$(tr -d '[:space:]' < artifacts/current)"
fi

python3 - "$TARGET" "$OLD_CURRENT" <<'PY'
import json
import os
import sys
from pathlib import Path

target = sys.argv[1]
old_current = sys.argv[2]
artifacts = Path("artifacts")
version_dir = artifacts / target
required = {
    "manifest.json",
    "index_manifest.json",
    "item_vectors.json",
    "feature_schema.json",
    "metrics.json",
}

if not version_dir.is_dir():
    raise SystemExit(f"Rollback target does not exist: {version_dir}")

for name in sorted(required):
    path = version_dir / name
    if not path.is_file():
        raise SystemExit(f"Rollback target is incomplete: missing {path}")
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Rollback target has invalid JSON: {path}: {exc}") from exc

manifest = json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))
if manifest.get("model_version") != target:
    raise SystemExit(
        f"Rollback target manifest mismatch: {manifest.get('model_version')} != {target}"
    )


def atomic_write(path: Path, value: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(value + "\n", encoding="utf-8")
    os.replace(temporary, path)


if old_current and old_current != target:
    atomic_write(artifacts / "previous", old_current)
atomic_write(artifacts / "current", target)
PY

if ! scripts/verify_contracts.py --scope artifacts; then
  if [[ -n "$OLD_CURRENT" ]]; then
    echo "Rollback verification failed; restoring current -> $OLD_CURRENT" >&2
    python3 - "$OLD_CURRENT" <<'PY'
import os
import sys
from pathlib import Path

path = Path("artifacts/current")
temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
temporary.write_text(sys.argv[1] + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
  fi
  exit 1
fi

NEW_CURRENT="$(tr -d '[:space:]' < artifacts/current)"
NEW_PREVIOUS="none"
if [[ -f artifacts/previous ]]; then
  NEW_PREVIOUS="$(tr -d '[:space:]' < artifacts/previous)"
fi

cat <<EOF
Rollback completed.
  current:  $NEW_CURRENT
  previous: $NEW_PREVIOUS
EOF
