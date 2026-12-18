#!/usr/bin/env bash
# 模块：构建在线服务
# 作用：gradle installDist，产出 online/rec-server-java/build/install/rec-server。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/online/rec-server-java"

if command -v gradle >/dev/null 2>&1; then
  exec gradle --no-daemon installDist
fi
if [[ -x ./gradlew ]]; then
  exec ./gradlew --no-daemon installDist
fi
echo "Gradle is required. Install Gradle 8.14+ or generate a wrapper." >&2
exit 1
