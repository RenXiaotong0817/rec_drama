#!/usr/bin/env bash
# 模块：灰度演练
# 作用：非破坏地跑 set→abort→promote，结束后恢复原 stable。
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STABLE="$(tr -d '[:space:]' < artifacts/current)"
if [[ -z "$STABLE" || ! -d "artifacts/$STABLE" ]]; then
  echo "stable artifact missing; run make publish or make ci first" >&2
  exit 1
fi

# Prefer a second published version for canary; otherwise clone stable under a drill name.
CANARY_CANDIDATE=""
for candidate in artifacts/*/manifest.json; do
  [[ -f "$candidate" ]] || continue
  name="$(basename "$(dirname "$candidate")")"
  if [[ "$name" != "$STABLE" && "$name" != "canary-drill-"* ]]; then
    CANARY_CANDIDATE="$name"
    break
  fi
done

DRILL_VERSION="canary-drill-$STABLE"
if [[ -z "$CANARY_CANDIDATE" ]]; then
  rm -rf "artifacts/$DRILL_VERSION"
  cp -R "artifacts/$STABLE" "artifacts/$DRILL_VERSION"
  CANARY_CANDIDATE="$DRILL_VERSION"
  CLEANUP_DRILL=1
else
  CLEANUP_DRILL=0
fi

echo "== canary drill =="
echo "stable=$STABLE canary=$CANARY_CANDIDATE"

bash scripts/canary.sh set --version "$CANARY_CANDIDATE" --traffic 10
bash scripts/canary.sh status

bash scripts/canary.sh abort
bash scripts/canary.sh status

bash scripts/canary.sh set --version "$CANARY_CANDIDATE" --traffic 10
bash scripts/canary.sh promote
bash scripts/canary.sh status

# Restore original stable so the drill does not leave the tree on canary.
if [[ "$STABLE" != "$(tr -d '[:space:]' < artifacts/current)" ]]; then
  bash scripts/rollback.sh --version "$STABLE" || {
    # rollback may need previous; force current back
    printf '%s\n' "$STABLE" >artifacts/current
  }
fi
bash scripts/canary.sh abort

if [[ "$CLEANUP_DRILL" == "1" ]]; then
  rm -rf "artifacts/$DRILL_VERSION"
fi

echo "canary drill completed; restored stable=$STABLE"
