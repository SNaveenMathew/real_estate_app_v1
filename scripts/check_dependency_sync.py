#!/usr/bin/env python3
"""Keep requirements.txt, pyproject.toml and uv.lock pinning the same dependencies.

Docker and CI install ``requirements.txt``; local development and the one-command test run use
``uv.lock``.  A pin edited in one place and not the others makes those environments diverge, so this
check compares:

  * requirements.txt  <-> pyproject.toml   (names, extras and exact versions)
  * pyproject.toml    <-> uv.lock          (the root package's metadata.requires-dist)
  * ``uv lock --check``                    (the resolved lock is current)

Run it directly (``python scripts/check_dependency_sync.py``); CI runs it before the test suite.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = ROOT / "requirements.txt"
PYPROJECT = ROOT / "pyproject.toml"
LOCK = ROOT / "uv.lock"

_PIN = re.compile(r"^\s*([A-Za-z0-9_.-]+)(?:\[([^\]]*)\])?\s*(==[^;\s]+)?\s*$")

Pin = tuple[tuple[str, ...], str]


def _name(value: str) -> str:
    """The normalized project name (PEP 503)."""
    return re.sub(r"[-_.]+", "-", value).lower()


def _parse_pin(line: str) -> tuple[str, Pin]:
    match = _PIN.match(line)
    if match is None:
        raise ValueError(f"unsupported dependency line: {line!r}")
    extras = tuple(sorted(extra.strip() for extra in (match.group(2) or "").split(",") if extra.strip()))
    specifier = (match.group(3) or "").replace(" ", "")
    if not specifier.startswith("=="):
        raise ValueError(f"dependency is not pinned with ==: {line!r}")
    return _name(match.group(1)), (extras, specifier)


def _pins(lines: list[str]) -> dict[str, Pin]:
    pins: dict[str, Pin] = {}
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, pin = _parse_pin(line)
        if name in pins:
            raise ValueError(f"duplicate dependency {name!r}")
        pins[name] = pin
    return pins


def requirements_pins(text: str) -> dict[str, Pin]:
    return _pins(text.splitlines())


def pyproject_pins(text: str) -> dict[str, Pin]:
    project = tomllib.loads(text)["project"]
    return _pins(project["dependencies"])


def lock_pins(text: str, project_name: str) -> dict[str, Pin] | None:
    """The root package's declared dependencies, as recorded by ``uv lock``."""
    packages = tomllib.loads(text).get("package", [])
    root = next((package for package in packages if _name(package.get("name", "")) == _name(project_name)), None)
    if root is None:
        return None
    pins: dict[str, Pin] = {}
    for requirement in root.get("metadata", {}).get("requires-dist", []):
        name = _name(requirement["name"])
        extras = tuple(sorted(requirement.get("extras", [])))
        specifier = (requirement.get("specifier") or "").replace(" ", "")
        pins[name] = (extras, specifier)
    return pins


def _compare(left: str, left_pins: dict[str, Pin], right: str, right_pins: dict[str, Pin]) -> list[str]:
    problems = []
    for name in sorted(left_pins.keys() - right_pins.keys()):
        problems.append(f"{name}: in {left} but not {right}")
    for name in sorted(right_pins.keys() - left_pins.keys()):
        problems.append(f"{name}: in {right} but not {left}")
    for name in sorted(left_pins.keys() & right_pins.keys()):
        if left_pins[name] != right_pins[name]:
            problems.append(f"{name}: {left} has {left_pins[name]}, {right} has {right_pins[name]}")
    return problems


def find_problems(require_uv: bool = True) -> list[str]:
    requirements = requirements_pins(REQUIREMENTS.read_text(encoding="utf-8"))
    project_text = PYPROJECT.read_text(encoding="utf-8")
    project = pyproject_pins(project_text)
    project_name = tomllib.loads(project_text)["project"]["name"]

    problems = _compare("requirements.txt", requirements, "pyproject.toml", project)
    locked = lock_pins(LOCK.read_text(encoding="utf-8"), project_name)
    if locked is None:
        problems.append(f"uv.lock has no package entry for project {project_name!r}")
    else:
        problems.extend(_compare("pyproject.toml", project, "uv.lock", locked))

    if require_uv:
        uv = shutil.which("uv")
        if uv is None:
            problems.append("uv is not installed; install it to verify uv.lock is current")
        else:
            result = subprocess.run(
                [uv, "lock", "--check"],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                output = (result.stdout + result.stderr).strip()
                problems.append(f"uv lock --check failed:\n{output}")
    return problems


def main() -> int:
    problems = find_problems()
    if problems:
        print("dependency pins or uv.lock are out of sync:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print("Run `uv lock` after changing pyproject.toml, and keep requirements.txt in step.", file=sys.stderr)
        return 1
    print("requirements.txt, pyproject.toml and uv.lock agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
