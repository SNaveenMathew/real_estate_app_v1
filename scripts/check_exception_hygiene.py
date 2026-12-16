"""Exception hygiene gate: every broad handler must say why it is broad.

``except Exception`` is right for an optional probe (tracing, a cache, one source in a load) and
wrong for a data path that should fail loudly.  The difference is not visible from the exception
type, so this gate asks for one word of intent on the handler line:

    except Exception:  # best-effort: tracing must never fail a turn

Accepted tags are ``best-effort``, ``optional``, ``startup``, ``cleanup`` and ``fallback``.
Narrowing the type (``except OSError:``) needs no tag.

New untagged handlers fail CI.  Pre-existing ones are listed in
``tests/golden/exception_hygiene_baseline.json``; the list only shrinks - add a tag, then run
``python scripts/check_exception_hygiene.py --update`` to remove the stale entry.  ``--update``
refuses to add a handler the baseline did not already contain; a deliberate new debt needs
``--force`` so the growth is visible in the same review.

Run the check with ``python scripts/check_exception_hygiene.py`` (CI does the same).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "golden" / "exception_hygiene_baseline.json"

#: Source trees this gate owns.  Tests, eval fixtures and generated temp data are out of scope.
SCAN_DIRS = ("agents", "api", "db", "services", "scripts")
SCAN_ROOT_FILES = (
    "config.py",
    "main.py",
    "observability.py",
    "run_eval.py",
    "setup_data.py",
    "update_eval_ground_truth.py",
)
SKIP_PARTS = {".git", ".venv", "__pycache__", "node_modules", "temp_data", "tests", "eval"}

_TAG = re.compile(r"#\s*(best-effort|optional|startup|cleanup|fallback)\s*:", re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    """One broad handler that carries no reason tag and no baseline entry."""

    path: str
    line: int
    qualname: str
    index: int

    def key(self) -> str:
        return f"{self.path}::{self.qualname}#{self.index}"

    def __str__(self) -> str:
        return (
            f"{self.path}:{self.line}: broad `except` needs a reason tag "
            f"(# best-effort:, # optional:, # startup:, # cleanup:, # fallback:) or a narrower type"
        )


def _is_broad(node: ast.expr | None) -> bool:
    if isinstance(node, ast.Name):
        return node.id in {"Exception", "BaseException"}
    if isinstance(node, ast.Tuple):
        return any(_is_broad(elt) for elt in node.elts)
    return False


def _tagged(lines: list[str], lineno: int) -> bool:
    return 1 <= lineno <= len(lines) and bool(_TAG.search(lines[lineno - 1]))


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str, lines: list[str]) -> None:
        self.path = path
        self.lines = lines
        self.stack: list[str] = []
        self.counters: dict[str, int] = defaultdict(int)
        self.findings: list[Finding] = []

    def _visit_scope(self, node: ast.AST, name: str) -> None:
        self.stack.append(name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_scope(node, node.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_scope(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_scope(node, node.name)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if _is_broad(node.type):
            scope = ".".join(self.stack) or "<module>"
            index = self.counters[scope]
            self.counters[scope] += 1
            if not _tagged(self.lines, node.lineno):
                self.findings.append(Finding(self.path, node.lineno, scope, index))
        self.generic_visit(node)


def source_paths(root: Path) -> list[Path]:
    paths: list[Path] = []
    for directory in SCAN_DIRS:
        base = root / directory
        if not base.is_dir():
            continue
        paths.extend(p for p in base.rglob("*.py") if not (SKIP_PARTS & set(p.parts)))
    paths.extend(root / name for name in SCAN_ROOT_FILES if (root / name).is_file())
    return sorted(set(paths))


def scan(root: Path = ROOT, accepted: set[str] | None = None) -> list[Finding]:
    """Every untagged, non-baselined broad handler under ``root``."""
    findings: list[Finding] = []
    for path in source_paths(root):
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
        except (OSError, SyntaxError) as exc:  # best-effort: report the file, keep scanning the rest
            print(f"{path}: cannot parse ({exc})", file=sys.stderr)
            continue
        visitor = _Visitor(str(path.relative_to(root)).replace("\\", "/"), source.splitlines())
        visitor.visit(tree)
        findings.extend(visitor.findings)
    if accepted is None:
        accepted = load_baseline()
    return [finding for finding in findings if finding.key() not in accepted]


def load_baseline(path: Path = BASELINE) -> set[str]:
    if not path.is_file():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data.get("accepted", []))


def update_baseline(root: Path = ROOT, baseline: Path = BASELINE, *, force: bool = False) -> list[Finding]:
    """Rewrite the baseline, refusing to accept handlers it did not already list."""
    findings = scan(root, accepted=set())
    current = load_baseline(baseline)
    new = {finding.key() for finding in findings}
    added = new - current
    if added and not force:
        raise SystemExit(
            f"refusing to grow the baseline by {len(added)} handler(s); tag them or pass --force "
            "with a reason in the review"
        )
    baseline.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "_comment": (
            "Broad handlers accepted before the evidence-tag gate. Shrink this list; never grow it "
            "without a reviewer seeing why in the same diff."
        ),
        "accepted": sorted(new),
    }
    baseline.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return findings


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="rewrite the accepted baseline")
    parser.add_argument(
        "--force",
        action="store_true",
        help="with --update, allow the baseline to accept a new handler",
    )
    args = parser.parse_args(argv)

    if args.update:
        findings = update_baseline(root, force=args.force)
        print(f"wrote {len(findings)} accepted broad handler(s) to {BASELINE}")
        return 0

    untagged = scan(root)
    if untagged:
        print("Broad exception handlers without a reason tag:", file=sys.stderr)
        for finding in untagged[:50]:
            print(f"  {finding}", file=sys.stderr)
        if len(untagged) > 50:
            print(f"  ... and {len(untagged) - 50} more", file=sys.stderr)
        print(
            "Tag the intentional ones, narrow the type when you can, or record a deliberate debt "
            "with `--update` in the same review.",
            file=sys.stderr,
        )
        return 1

    checked = len(source_paths(root))
    print(f"exception hygiene: {checked} files checked, every broad handler is tagged or baselined")
    return 0


if __name__ == "__main__":
    sys.exit(main())
