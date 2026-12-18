#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report jscpd clones that touch lines a pull request adds.

Reads a jscpd JSON report and the output of
`git diff --unified=0 base...head`, keeps the clones where at least one side
overlaps an added line range, and writes a Markdown body for a sticky PR
comment. The number of reported clones goes to $GITHUB_OUTPUT as `count`.

This is advisory only: every failure path still exits 0.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

MARKER = "<!-- jscpd-notice -->"

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


_ESCAPES = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13, '"': 34, "\\": 92}


def _unquote(path: str) -> str:
    """Undo git's C-style quoting of unusual paths ("b/a\\tb", octal UTF-8 bytes)."""
    raw = bytearray()
    i = 0
    while i < len(path):
        ch = path[i]
        if ch == "\\" and i + 1 < len(path):
            nxt = path[i + 1]
            if nxt in "01234567":
                raw.append(int(path[i + 1 : i + 4], 8))
                i += 4
                continue
            raw.append(_ESCAPES.get(nxt, ord(nxt)))
            i += 2
            continue
        raw.extend(ch.encode("utf-8"))
        i += 1
    return raw.decode("utf-8", "replace")


def _diff_path(header: str) -> str | None:
    """Return the new-side path from a `+++ ` line, or None for deletions."""
    path = header[4:].rstrip("\n")
    if len(path) >= 2 and path.startswith('"') and path.endswith('"'):
        path = _unquote(path[1:-1])
    if path == "/dev/null":
        return None
    path = path.removeprefix("b/")
    return path


def parse_added_ranges(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Map each file to the inclusive (start, end) line ranges added on the new side."""
    added: dict[str, list[tuple[int, int]]] = {}
    current: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            current = _diff_path(line)
            continue
        if current is None:
            continue
        match = _HUNK.match(line)
        if not match:
            continue
        start = int(match.group(1))
        count = 1 if match.group(2) is None else int(match.group(2))
        if count == 0:
            continue
        added.setdefault(current, []).append((start, start + count - 1))
    return added


def _normalize(path: str) -> str:
    return path.removeprefix("./")


def _overlaps(ranges: list[tuple[int, int]], start: int, end: int) -> bool:
    return any(lo <= end and start <= hi for lo, hi in ranges)


def select_clones(report: dict, added: dict[str, list[tuple[int, int]]]) -> list[dict]:
    """Keep clones where either side overlaps an added range, ordered by size."""
    selected = []
    seen = set()
    for clone in report.get("duplicates", []):
        sides = []
        for key in ("firstFile", "secondFile"):
            side = clone[key]
            sides.append((_normalize(side["name"]), int(side["start"]), int(side["end"])))
        if not any(_overlaps(added.get(name, []), start, end) for name, start, end in sides):
            continue
        ident = tuple(sorted(sides))
        if ident in seen:
            continue
        seen.add(ident)
        selected.append({"lines": int(clone.get("lines", 0)), "format": clone.get("format", ""), "sides": sides})
    selected.sort(key=lambda c: (-c["lines"], c["sides"]))
    return selected


def _location(name: str, start: int, end: int, repo: str | None, sha: str | None) -> str:
    label = f"{name}:{start}-{end}".replace("`", "'")
    if repo and sha:
        return f"[`{label}`](https://github.com/{repo}/blob/{sha}/{name}#L{start}-L{end})"
    return f"`{label}`"


def render(clones: list[dict], repo: str | None = None, sha: str | None = None, limit: int = 50) -> str:
    out = [MARKER, "### Duplicated code touching this PR", ""]
    if not clones:
        out.append("No duplicated blocks (jscpd, 70+ tokens) overlap lines added in this PR.")
        return "\n".join(out) + "\n"
    out.append(
        f"jscpd found {len(clones)} duplicated block(s) of 70+ tokens where at least one side "
        "overlaps lines this PR adds. This is informational and never blocks the merge."
    )
    out.append("")
    out.append("| Lines | Format | Location | Duplicate of |")
    out.append("| ---: | --- | --- | --- |")
    for clone in clones[:limit]:
        first, second = clone["sides"]
        out.append(
            f"| {clone['lines']} | {clone['format']} | "
            f"{_location(*first, repo, sha)} | {_location(*second, repo, sha)} |"
        )
    if len(clones) > limit:
        out.append("")
        out.append(f"...and {len(clones) - limit} more; see the job summary for the full list.")
    return "\n".join(out) + "\n"


def _set_output(name: str, value: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path, help="jscpd-report.json")
    parser.add_argument("--diff", required=True, type=Path, help="git diff --unified=0 output")
    parser.add_argument("--out", required=True, type=Path, help="Markdown body to write")
    parser.add_argument("--repo", help="owner/name, used for blob links")
    parser.add_argument("--sha", help="head commit, used for blob links")
    parser.add_argument("--limit", type=int, default=50, help="max clones listed in the body")
    parser.add_argument("--summary", type=Path, help="also write an unabridged body here")
    args = parser.parse_args(argv)

    count = 0
    try:
        if not args.report.is_file():
            print(f"jscpd report not found at {args.report}; nothing to report", file=sys.stderr)
            clones = []
        else:
            report = json.loads(args.report.read_text(encoding="utf-8"))
            added = parse_added_ranges(args.diff.read_text(encoding="utf-8", errors="replace"))
            clones = select_clones(report, added)
        count = len(clones)
        args.out.write_text(render(clones, args.repo, args.sha, args.limit), encoding="utf-8")
        if args.summary:
            args.summary.write_text(render(clones, args.repo, args.sha, limit=len(clones)), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - advisory tool: report, never fail the job
        print(f"jscpd notice failed: {exc}", file=sys.stderr)
        count = 0
    _set_output("count", str(count))
    print(f"{count} clone(s) overlap added lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
