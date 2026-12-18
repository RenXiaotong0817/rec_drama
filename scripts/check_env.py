#!/usr/bin/env python3
"""
模块：环境检查
作用：校验 Python/Java/Gradle 版本与关键目录文件是否齐全。
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 9)
REQUIRED_JAVA_MAJOR = 17
MIN_GRADLE = (8, 14)


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def run(command: list[str]) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    output = "\n".join(
        part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
    )
    return completed.returncode, output


def parse_version(value: str) -> tuple[int, ...] | None:
    match = re.search(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?", value)
    if not match:
        return None
    return tuple(int(part) for part in match.groups(default="0"))


def check_python() -> CheckResult:
    version = sys.version_info[:3]
    ok = version[:2] >= MIN_PYTHON
    return CheckResult(
        "Python",
        ok,
        f"{version[0]}.{version[1]}.{version[2]} "
        f"(required >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})",
    )


def check_java() -> CheckResult:
    java = shutil.which("java")
    if not java:
        return CheckResult("Java", False, "java command not found")
    code, output = run([java, "-version"])
    first_line = output.splitlines()[0] if output else "no version output"
    version = parse_version(first_line)
    ok = code == 0 and version is not None and version[0] == REQUIRED_JAVA_MAJOR
    return CheckResult(
        "Java",
        ok,
        f"{first_line} (required major version {REQUIRED_JAVA_MAJOR})",
    )


def gradle_command() -> list[str] | None:
    wrapper = ROOT / "gradlew"
    if wrapper.is_file():
        return [str(wrapper)]
    gradle = shutil.which("gradle")
    return [gradle] if gradle else None


def check_gradle() -> CheckResult:
    command = gradle_command()
    if command is None:
        return CheckResult(
            "Gradle",
            False,
            "neither ./gradlew nor gradle command was found",
        )
    code, output = run([*command, "--version"])
    match = re.search(r"^Gradle\s+(\d+(?:\.\d+){1,2})", output, re.MULTILINE)
    version = parse_version(match.group(1)) if match else None
    ok = code == 0 and version is not None and version[:2] >= MIN_GRADLE
    source = "wrapper" if command[0] == str(ROOT / "gradlew") else command[0]
    displayed = match.group(1) if match else "unknown"
    return CheckResult(
        "Gradle",
        ok,
        f"{displayed} via {source} "
        f"(required >= {MIN_GRADLE[0]}.{MIN_GRADLE[1]})",
    )


def check_project_root() -> CheckResult:
    required = [
        "Makefile",
        "offline/local_pipeline.py",
        "nearline/publish_local.py",
        "online/rec-server-java/build.gradle",
        "scripts/generate_seed.py",
        "conf/local/application.yml",
        "conf/local/exp_layers.yaml",
    ]
    missing = [relative for relative in required if not (ROOT / relative).is_file()]
    return CheckResult(
        "Project files",
        not missing,
        f"root={ROOT}" if not missing else f"missing: {', '.join(missing)}",
    )


def check_directories() -> CheckResult:
    required = ["data", "artifacts", "scripts", "offline", "nearline", "online"]
    missing = [relative for relative in required if not (ROOT / relative).is_dir()]
    return CheckResult(
        "Project directories",
        not missing,
        "all required directories exist"
        if not missing
        else f"missing: {', '.join(missing)}",
    )


def main() -> int:
    checks = [
        check_python(),
        check_java(),
        check_gradle(),
        check_project_root(),
        check_directories(),
    ]

    print(f"Project root: {ROOT}\n")
    for result in checks:
        status = "OK" if result.ok else "FAIL"
        print(f"[{status:<4}] {result.name:<20} {result.detail}")

    failures = [result for result in checks if not result.ok]
    if failures:
        print(f"\nEnvironment check failed: {len(failures)} problem(s).", file=sys.stderr)
        return 1

    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
