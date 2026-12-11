# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import http.client
import importlib.util
import io
import json
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "baseline", Path(__file__).resolve().parents[1] / "compliance" / "baseline.py"
)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

RELEASE_JOB = "Trigger GitLab release pipeline"
URL = "https://api.github.com/repos/o/r/actions/runs/1/jobs"


def http_error(code):
    return urllib.error.HTTPError(URL, code, "error", {}, io.BytesIO(b"{}"))


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeJobsApi:
    """Serves a run's jobs page by page. GitHub answered HTTP 502 for pages of 100 jobs and served pages of 50."""

    def __init__(self, jobs):
        self.jobs = jobs
        self.served = 0

    def __call__(self, url, token, raw=False):
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        size, page = int(query["per_page"][0]), int(query["page"][0])
        if size > 50:
            raise http_error(502)
        chunk = self.jobs[(page - 1) * size:page * size]
        self.served += len(chunk)
        return {"jobs": chunk}


def run_jobs(count, release_conclusion, release_last):
    jobs = [{"name": f"job {i}", "conclusion": "success"} for i in range(count - 1)]
    release = {"name": RELEASE_JOB, "conclusion": release_conclusion}
    return jobs + [release] if release_last else [release] + jobs


class JobSucceededTests(unittest.TestCase):
    def test_finds_the_release_job_in_a_large_run(self):
        # 174 jobs over two attempts, like the run whose page of 100 returned HTTP 502.
        api = FakeJobsApi(run_jobs(174, "success", release_last=True))
        with patch.object(baseline, "get", api):
            self.assertTrue(baseline.job_succeeded("o/r", 1, RELEASE_JOB, "token"))

    def test_reads_every_page_before_answering_no(self):
        api = FakeJobsApi(run_jobs(174, "skipped", release_last=False))
        with patch.object(baseline, "get", api):
            self.assertFalse(baseline.job_succeeded("o/r", 1, RELEASE_JOB, "token"))
        self.assertEqual(api.served, 174)


class GetTests(unittest.TestCase):
    def test_retries_a_server_error(self):
        ok = FakeResponse(json.dumps({"ok": True}).encode())
        with patch("urllib.request.urlopen", side_effect=[http_error(502), ok]) as urlopen, patch("time.sleep"):
            self.assertEqual(baseline.get(URL, "token"), {"ok": True})
        self.assertEqual(urlopen.call_count, 2)

    def test_gives_up_after_three_attempts(self):
        errors = [http_error(502), http_error(503), http_error(504)]
        with patch("urllib.request.urlopen", side_effect=errors) as urlopen, patch("time.sleep"):
            with self.assertRaises(urllib.error.HTTPError):
                baseline.get(URL, "token")
        self.assertEqual(urlopen.call_count, 3)

    def test_retries_a_dropped_connection(self):
        ok = FakeResponse(json.dumps({"ok": True}).encode())
        dropped = http.client.RemoteDisconnected("Remote end closed connection without response")
        with patch("urllib.request.urlopen", side_effect=[dropped, ok]) as urlopen, patch("time.sleep"):
            self.assertEqual(baseline.get(URL, "token"), {"ok": True})
        self.assertEqual(urlopen.call_count, 2)

    def test_retries_a_connection_error(self):
        ok = FakeResponse(json.dumps({"ok": True}).encode())
        reset = urllib.error.URLError(ConnectionResetError(104, "Connection reset by peer"))
        with patch("urllib.request.urlopen", side_effect=[reset, ok]) as urlopen, patch("time.sleep"):
            self.assertEqual(baseline.get(URL, "token"), {"ok": True})
        self.assertEqual(urlopen.call_count, 2)

    def test_gives_up_after_three_dropped_connections(self):
        errors = [http.client.RemoteDisconnected("Remote end closed connection without response") for _ in range(3)]
        with patch("urllib.request.urlopen", side_effect=errors) as urlopen, patch("time.sleep"):
            with self.assertRaises(http.client.RemoteDisconnected):
                baseline.get(URL, "token")
        self.assertEqual(urlopen.call_count, 3)

    def test_does_not_retry_a_client_error(self):
        with patch("urllib.request.urlopen", side_effect=[http_error(404)]) as urlopen, patch("time.sleep"):
            with self.assertRaises(urllib.error.HTTPError):
                baseline.get(URL, "token")
        self.assertEqual(urlopen.call_count, 1)


if __name__ == "__main__":
    unittest.main()
