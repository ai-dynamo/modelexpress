# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""jscpd_pr_notice.py keeps only clones that overlap lines a PR adds."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "jscpd_pr_notice.py"
_spec = importlib.util.spec_from_file_location("jscpd_pr_notice", SCRIPT)
notice = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(notice)

DIFF = """\
diff --git a/src/a.py b/src/a.py
index 1111111..2222222 100644
--- a/src/a.py
+++ b/src/a.py
@@ -10,0 +11,5 @@ def f():
+x
+x
+x
+x
+x
@@ -40 +45 @@ def g():
-old
+new
@@ -60,3 +64,0 @@ def h():
-gone
-gone
-gone
diff --git a/src/new.rs b/src/new.rs
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/new.rs
@@ -0,0 +1,30 @@
+fn main() {}
diff --git a/src/deleted.py b/src/deleted.py
deleted file mode 100644
index 4444444..0000000
--- a/src/deleted.py
+++ /dev/null
@@ -1,20 +0,0 @@
-gone
diff --git "a/docs/odd\\tname.md" "b/docs/odd\\tname.md"
--- "a/docs/odd\\tname.md"
+++ "b/docs/odd\\tname.md"
@@ -1,0 +2,2 @@
+a
+b
"""


def clone(first, second, lines=10, fmt="python"):
    def side(spec):
        name, start, end = spec
        return {"name": name, "start": start, "end": end}

    return {"format": fmt, "lines": lines, "firstFile": side(first), "secondFile": side(second)}


class ParseAddedRangesTest(unittest.TestCase):
    def test_ranges_per_file(self):
        added = notice.parse_added_ranges(DIFF)
        self.assertEqual(added["src/a.py"], [(11, 15), (45, 45)])
        self.assertEqual(added["src/new.rs"], [(1, 30)])
        self.assertNotIn("src/deleted.py", added)
        self.assertEqual(added["docs/odd\tname.md"], [(2, 3)])

    def test_unquotes_octal_utf8(self):
        self.assertEqual(notice._diff_path('+++ "b/caf\\303\\251.py"'), "café.py")


class SelectClonesTest(unittest.TestCase):
    def setUp(self):
        self.added = notice.parse_added_ranges(DIFF)

    def test_keeps_clone_when_either_side_overlaps(self):
        report = {
            "duplicates": [
                clone(("src/a.py", 13, 30), ("src/b.py", 1, 18), lines=18),
                clone(("src/b.py", 100, 120), ("./src/new.rs", 25, 45), lines=21, fmt="rust"),
            ]
        }
        got = notice.select_clones(report, self.added)
        self.assertEqual([c["lines"] for c in got], [21, 18])
        self.assertEqual(got[0]["sides"][1], ("src/new.rs", 25, 45))

    def test_drops_clones_outside_added_lines(self):
        report = {
            "duplicates": [
                clone(("src/a.py", 1, 10), ("src/b.py", 1, 10)),  # ends just before the hunk at 11
                clone(("src/a.py", 16, 44), ("src/c.py", 1, 29)),  # between hunks
                clone(("src/a.py", 64, 70), ("src/c.py", 50, 56)),  # where lines were only deleted
                clone(("src/deleted.py", 1, 20), ("src/c.py", 1, 20)),
            ]
        }
        self.assertEqual(notice.select_clones(report, self.added), [])

    def test_boundary_lines_count(self):
        report = {"duplicates": [clone(("src/a.py", 45, 60), ("src/b.py", 1, 16))]}
        self.assertEqual(len(notice.select_clones(report, self.added)), 1)

    def test_dedupes_mirrored_pairs(self):
        report = {
            "duplicates": [
                clone(("src/a.py", 11, 20), ("src/b.py", 1, 10)),
                clone(("src/b.py", 1, 10), ("src/a.py", 11, 20)),
            ]
        }
        self.assertEqual(len(notice.select_clones(report, self.added)), 1)


class RenderTest(unittest.TestCase):
    def test_body_has_marker_and_links(self):
        clones = [{"lines": 18, "format": "python", "sides": [("src/a.py", 13, 30), ("src/b.py", 1, 18)]}]
        body = notice.render(clones, repo="org/repo", sha="abc123")
        self.assertTrue(body.startswith(notice.MARKER))
        self.assertIn("[`src/a.py:13-30`](https://github.com/org/repo/blob/abc123/src/a.py#L13-L30)", body)
        self.assertIn("never blocks", body)

    def test_empty_body_still_has_marker(self):
        body = notice.render([])
        self.assertTrue(body.startswith(notice.MARKER))
        self.assertIn("No duplicated blocks", body)

    def test_limit_truncates(self):
        clones = [{"lines": 5, "format": "go", "sides": [("a.go", i, i + 4), ("b.go", i, i + 4)]} for i in range(5)]
        body = notice.render(clones, limit=2)
        self.assertEqual(body.count("| 5 | go |"), 2)
        self.assertIn("3 more", body)


class MainTest(unittest.TestCase):
    def run_main(self, report):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "pr.diff").write_text(DIFF)
            if report is not None:
                (tmp / "report.json").write_text(json.dumps(report))
            output = tmp / "github_output"
            old = os.environ.get("GITHUB_OUTPUT")
            os.environ["GITHUB_OUTPUT"] = str(output)
            try:
                rc = notice.main(
                    [
                        "--report",
                        str(tmp / "report.json"),
                        "--diff",
                        str(tmp / "pr.diff"),
                        "--out",
                        str(tmp / "body.md"),
                        "--summary",
                        str(tmp / "summary.md"),
                    ]
                )
            finally:
                if old is None:
                    del os.environ["GITHUB_OUTPUT"]
                else:
                    os.environ["GITHUB_OUTPUT"] = old
            read = lambda p: p.read_text() if p.exists() else None
            return rc, output.read_text(), read(tmp / "body.md"), read(tmp / "summary.md")

    def test_writes_count_and_body(self):
        report = {"duplicates": [clone(("src/a.py", 13, 30), ("src/b.py", 1, 18))]}
        rc, out, body, summary = self.run_main(report)
        self.assertEqual(rc, 0)
        self.assertEqual(out, "count=1\n")
        self.assertIn("src/a.py:13-30", body)
        self.assertEqual(body, summary)

    def test_missing_report_is_not_an_error(self):
        rc, out, body, _ = self.run_main(None)
        self.assertEqual(rc, 0)
        self.assertEqual(out, "count=0\n")
        self.assertIn(notice.MARKER, body)

    def test_malformed_report_is_not_an_error(self):
        rc, out, body, _ = self.run_main({"duplicates": [{"firstFile": {}}]})
        self.assertEqual(rc, 0)
        self.assertEqual(out, "count=0\n")
        self.assertIsNone(body)  # no body, so the workflow leaves any sticky comment alone


if __name__ == "__main__":
    unittest.main()
