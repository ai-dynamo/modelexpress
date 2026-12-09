# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import graphlib
import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"
ROOT = WORKFLOWS.parents[1]


def workflow(name):
    return yaml.load((WORKFLOWS / name).read_text(), Loader=yaml.BaseLoader)


def execute(script, environment):
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "output"
        result = subprocess.run(
            ["bash", "-e", "-o", "pipefail"], input=script, text=True,
            capture_output=True,
            env={**os.environ, **environment, "GITHUB_OUTPUT": str(output)},
        )
        values = dict(line.split("=", 1) for line in output.read_text().splitlines()) if output.exists() else {}
        return result, values


class NightlyWorkflowTests(unittest.TestCase):
    def test_only_coverage_receives_oidc_permission(self):
        core = workflow("modelexpress-core-ci.yml")
        self.assertEqual(core.get("permissions"), {"contents": "read"})
        oidc_jobs = [
            name for name, job in core["jobs"].items()
            if job.get("permissions", core["permissions"]).get("id-token") == "write"
        ]
        self.assertEqual(oidc_jobs, ["code-coverage"])

    def test_slack_failure_payload_preserves_quotes_backslashes_and_newlines(self):
        steps = workflow("notify-slack.yml")["jobs"]["notify-slack"]["steps"]
        names = ['Test "quoted" path C:\\models\nanother line', "second lane"]
        jobs = {"jobs": [{"name": name, "status": "completed", "conclusion": "failure"} for name in names]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "jobs.json").write_text(json.dumps(jobs))
            script = 'curl() { cat "$JOB_RESPONSE"; }\n' + steps[0]["run"]
            script = script.replace("${{ github.repository }}", "example/repo").replace("${{ github.run_id }}", "123")
            result, values = execute(script, {
                "JOB_RESPONSE": str(root / "jobs.json"), "GITHUB_ENV": str(root / "env"),
                "GITHUB_TOKEN": "test-token", "IGNORED_JOBS": "", "FORCE_ALERT": "false",
            })
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(values["has_failures"], "true")
            failed = (root / "env").read_text().split("FAILED_JOBS<<EOF\n", 1)[1].rsplit("\nEOF\n", 1)[0]
        payload = steps[1]["with"]["payload"]
        payload = payload.replace("${{ toJSON(env.FAILED_JOBS) }}", json.dumps(failed))
        payload = payload.replace("${{ env.FAILED_JOBS }}", failed)
        parsed = yaml.safe_load(payload)
        self.assertEqual(parsed["blocks"][2]["text"]["text"], "\n".join(f":failed: {name}" for name in names))

    def test_preflight_rejects_forks_and_non_main_refs(self):
        script = workflow("nightly-ci.yml")["jobs"]["preflight"]["steps"][0]["run"]
        for repository, ref, expected in [
            ("ai-dynamo/modelexpress", "refs/heads/main", 0),
            ("contributor/modelexpress", "refs/heads/main", 1),
            ("ai-dynamo/modelexpress", "refs/heads/feature", 1),
            ("ai-dynamo/modelexpress", "refs/tags/main", 1),
        ]:
            with self.subTest(repository=repository, ref=ref):
                result, _ = execute(script, {"REPOSITORY": repository, "REF": ref})
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_gpu_slots_support_main_runs_and_preserve_pr_assignment(self):
        admission = workflow("modelexpress-inference-gpu-ci.yml")["jobs"]["admission-slots"]
        self.assertEqual(admission["steps"][0]["env"]["MX_CI_A100B_CONCURRENCY"],
                         "${{ vars.MX_CI_A100B_CONCURRENCY || '1' }}")
        inference = admission["steps"][0]["run"]
        rl = workflow("modelexpress-rl-ci.yml")["jobs"]
        validate = next(step["run"] for step in rl["validate"]["steps"] if step.get("id") == "inputs")
        validate = "python3 - <<'PYTHON' >> \"$GITHUB_OUTPUT\"\n" + validate.split("python3 - <<'PYTHON' >> \"$GITHUB_OUTPUT\"\n", 1)[1]
        vime = rl["build-vime-delta-refit"]["steps"][0]["run"]
        for event, ref, seed in [
            ("schedule", "refs/heads/main", 1001),
            ("workflow_dispatch", "refs/heads/main", 1001),
            ("push", "refs/heads/pull-request/42", 42),
        ]:
            with self.subTest(event=event):
                environment = {
                    "GITHUB_EVENT_NAME": event, "GITHUB_REF": ref,
                    "GITHUB_RUN_ID": "1001", "PR_NUMBER": "0",
                    "MX_CI_GPU_CONCURRENCY": "8", "MX_CI_A100B_CONCURRENCY": "4",
                    "MX_CI_RL_GPU_CONCURRENCY": "4",
                }
                result, values = execute(inference, environment)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(values["slots"]), [(seed + i) % 8 for i in range(20)])
                self.assertEqual(json.loads(values["a100b_slots"]), [(seed + i) % 4 for i in range(6)])
                result, values = execute(validate, environment)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(values["gpu_slot"], str(seed % 4))
                result, values = execute(vime, {**environment, "GPU_SLOT": values["gpu_slot"]})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(values["gpu_slot"], str((seed + 1) % 4))

    def test_inference_tests_wait_only_for_their_worker_image(self):
        jobs = workflow("modelexpress-inference-ci.yml")["jobs"]
        for framework in ["vllm", "sglang", "sglang-mooncake", "dynamo-vllm", "dynamo-sglang"]:
            with self.subTest(framework=framework):
                gpu = jobs[f"gpu-tests-{framework}"]
                self.assertEqual(set(gpu["needs"]), {
                    f"build-client-{framework}", "build-server", "ensure-vcluster",
                })
                self.assertEqual(gpu["with"]["framework"], framework)
        for framework in ["vllm", "sglang"]:
            streamer = jobs[f"model-streamer-{framework}"]
            self.assertEqual(streamer["needs"], [f"build-client-{framework}"])
            self.assertEqual(len(streamer["strategy"]["matrix"]["include"]), 2)
        self.assertEqual(set(jobs["gpu-cleanup"]["needs"]), {
            f"gpu-tests-{framework}"
            for framework in ["vllm", "sglang", "sglang-mooncake", "dynamo-vllm", "dynamo-sglang", "large"]
        })

    def test_workflow_level_supersession_preserves_cleanup(self):
        e2e = workflow("modelexpress-e2e-ci.yml")
        self.assertEqual(e2e["concurrency"], {
            "group": "${{ github.workflow }}-${{ github.ref }}",
            "cancel-in-progress": "true",
        })

        inference = workflow("modelexpress-inference-ci.yml")
        rl = workflow("modelexpress-rl-ci.yml")
        for child in [inference, rl]:
            self.assertNotIn("concurrency_key", child["on"]["workflow_call"]["inputs"])
            for job in child["jobs"].values():
                self.assertNotIn("concurrency", job)

        self.assertIn("always()", inference["jobs"]["gpu-cleanup"]["if"])
        self.assertIn("always()", rl["jobs"]["cleanup"]["if"])
        self.assertEqual(rl["concurrency"], {
            "group": "${{ github.workflow }}-${{ github.event.issue.number || github.run_id }}",
            "cancel-in-progress": "${{ github.event_name == 'issue_comment' }}",
        })

        nightly = workflow("nightly-ci.yml")["jobs"]
        self.assertNotIn("concurrency_key", nightly["inference-tests"]["with"])
        self.assertNotIn("concurrency_key", nightly["rl-tests"]["with"])

    def test_large_gpu_tests_wait_for_all_small_tests(self):
        jobs = workflow("modelexpress-inference-ci.yml")["jobs"]
        large = jobs["gpu-tests-large"]
        small = {f"gpu-tests-{framework}" for framework in [
            "vllm", "sglang", "sglang-mooncake", "dynamo-vllm", "dynamo-sglang",
        ]}
        prerequisites = {
            "build-server", "ensure-vcluster", "build-client-vllm",
            "build-client-sglang", "build-client-dynamo-vllm", "build-client-dynamo-sglang",
        }
        self.assertEqual(set(large["needs"]), small | prerequisites)
        self.assertNotIn("if", large)
        self.assertEqual(large["with"]["framework"], "large")
        self.assertIn("gpu-tests-large", jobs["gpu-cleanup"]["needs"])
        self.assertIn("gpu-tests-large", jobs["status-check"]["needs"])
        gpu = workflow("modelexpress-inference-gpu-ci.yml")["jobs"]["test"]
        self.assertIn("matrix.large && 'modelexpress-gpu-a100a-large-workload'", gpu["concurrency"]["group"])
        self.assertEqual(gpu["concurrency"]["cancel-in-progress"], "false")

    def test_inference_matrix_has_only_real_cases(self):
        jobs = workflow("modelexpress-inference-gpu-ci.yml")["jobs"]
        self.assertEqual(set(jobs), {"admission-slots", "test"})
        test = jobs["test"]
        self.assertNotIn("if", test)
        include = test["strategy"]["matrix"]["include"]
        match = re.search(r"fromJSON\('((?:''|[^'])*)'\)", include)
        partitions = json.loads(match[1].replace("''", "'"))
        self.assertEqual({key: len(rows) for key, rows in partitions.items()}, {
            "vllm": 7, "sglang": 3, "sglang-mooncake": 1, "dynamo-vllm": 1, "dynamo-sglang": 1, "large": 7,
        })
        namespaces = set()
        for framework, cases in partitions.items():
            for case in cases:
                if framework == "large":
                    self.assertTrue(case["large"])
                else:
                    self.assertEqual(case["framework"], framework)
                    self.assertFalse(case.get("large", False))
                self.assertNotIn("${{", case["name"])
                self.assertNotIn("${{", case["namespace"])
                self.assertNotIn(case["namespace"], namespaces)
                namespaces.add(case["namespace"])
                self.assertIn(case["kind"], {"p2p", "fleet", "dynamo", "stale"})
                if case["kind"] == "dynamo":
                    suffix = "-39868265163-10"
                    grove_label = f"{case['namespace']}{suffix}-{case['dgd_name']}{suffix}"
                    self.assertLessEqual(len(grove_label), 63, grove_label)
        large = [case for cases in partitions.values() for case in cases if case.get("large")]
        self.assertEqual(sorted(case["fleet_size"] for case in large if case["kind"] == "fleet"), ["15", "5", "5"])
        self.assertEqual(
            {case["name"] for case in large if case["kind"] != "fleet"},
            {
                "P2P TP test (vllm TP=2 multi-node)",
                "P2P TP test (sglang TP=2 multi-node)",
                "P2P test with Dynamo (sglang disaggregated)",
                "P2P test with Dynamo (disaggregated)",
            },
        )
        # Select the pool's slot array before indexing: slot zero must not
        # fall through to the A100a array under expression truthiness rules.
        lane = test["env"]["MX_CI_GPU_LANE"]
        self.assertIn("a100b_slots) || fromJSON(needs.admission-slots.outputs.slots))[matrix.gpu_slot]", lane)

    def test_sglang_mla_uses_fixed_token_pool_and_strict_vram_parity(self):
        manifest = yaml.load(
            (ROOT / "ci/k8s/client/sgl/manifest-azure-tp2.yaml").read_text(),
            Loader=yaml.BaseLoader,
        )
        args = manifest["spec"]["template"]["spec"]["containers"][0]["args"]
        cap_index = args.index("--max-total-tokens")
        self.assertEqual(args[cap_index + 1], "131072")

        action = yaml.load(
            (ROOT / ".github/actions/run-mx-p2p-test/action.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        wait = next(
            step
            for step in action["runs"]["steps"]
            if step.get("name") == "Wait for target /health to return 200"
        )
        self.assertIn('\n    "0.5"\n', wait["run"])

    def test_inference_status_rejects_missing_or_failed_frameworks(self):
        status = workflow("modelexpress-inference-ci.yml")["jobs"]["status-check"]
        results = {job: {"result": "success"} for job in status["needs"]}
        results["gpu-cleanup"]["result"] = "skipped"
        script = status["steps"][0]["run"]
        def check(values):
            command = script.replace("${{ toJson(needs) }}", json.dumps(values))
            return execute(command, {})[0]
        self.assertEqual(check(results).returncode, 0)
        for job in status["needs"]:
            if job == "gpu-cleanup":
                continue
            for result in ["failure", "cancelled", "skipped"]:
                with self.subTest(job=job, result=result):
                    changed = {**results, job: {"result": result}}
                    self.assertNotEqual(check(changed).returncode, 0)
        self.assertNotEqual(check({**results, "gpu-cleanup": {"result": "failure"}}).returncode, 0)

    def test_status_requires_every_enabled_suite(self):
        status = workflow("nightly-ci.yml")["jobs"]["nightly-status"]
        results = {job: {"result": "success"} for job in status["needs"]}
        results["manual-release-approval"]["result"] = "skipped"
        environment = {"RELEASE": "false", "RUN_TESTS": "true", "SKIP_GITLAB": "false"}
        script = next(step["run"] for step in status["steps"] if step.get("name") == "Verify results")
        result, _ = execute(script, {**environment, "RESULTS": json.dumps(results)})
        self.assertEqual(result.returncode, 0, result.stderr)
        for suite in ["core-tests", "inference-tests", "rl-tests"]:
            for conclusion in ["skipped", "failure", "cancelled"]:
                with self.subTest(suite=suite, conclusion=conclusion):
                    changed = {**results, suite: {"result": conclusion}}
                    result, _ = execute(script, {**environment, "RESULTS": json.dumps(changed)})
                    self.assertNotEqual(result.returncode, 0)
        for suite in ["core-tests", "inference-tests", "rl-tests"]:
            results[suite]["result"] = "skipped"
        result, _ = execute(script, {**environment, "RUN_TESTS": "false", "RESULTS": json.dumps(results)})
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_cleanup_image_install_retries_and_preserves_failure(self):
        script = (ROOT / "ci/bench/Dockerfile.cleanup").read_text().split("RUN python3 - <<'PYTHON'\n", 1)[1].rsplit("\nPYTHON", 1)[0]
        lock = b'[[package]]\nname = "boto3"\nversion = "1.43.0"\n'
        error = subprocess.CalledProcessError(2, "pip")
        timeout = subprocess.TimeoutExpired("pip", 300)
        for failures in [[], [error], [timeout], [error, error, error], [timeout, timeout, timeout]]:
            with self.subTest(failures=failures), patch("builtins.open", return_value=io.BytesIO(lock)), \
                    patch("subprocess.check_call", side_effect=[*failures, 0]) as install, \
                    patch("time.sleep") as sleep:
                if len(failures) == 3:
                    with self.assertRaises(type(failures[-1])):
                        exec(compile(script, "Dockerfile.cleanup", "exec"), {})
                else:
                    exec(compile(script, "Dockerfile.cleanup", "exec"), {})
                self.assertEqual(install.call_count, min(len(failures) + 1, 3))
                self.assertEqual(sleep.call_count, min(len(failures), 2))
                self.assertEqual(install.call_args.kwargs["timeout"], 300)
                self.assertIn("boto3==1.43.0", install.call_args.args[0])

    def test_python_toolchain_setup_is_bounded_and_failure_is_not_hidden(self):
        job = workflow("modelexpress-core-ci.yml")["jobs"]["python-test"]
        setup = next(step for step in job["steps"] if step.get("name") == "Install C toolchain")
        self.assertEqual(setup["timeout-minutes"], "5")
        self.assertLess(int(setup["timeout-minutes"]), int(job["timeout-minutes"]))
        stubs = """
command() { return "$COMPILER_MISSING"; }
sudo() { printf '%s\n' "$*"; return "$APT_STATUS"; }
g++() { echo compiler-ready; }
"""
        for missing, apt_status in [("0", "0"), ("1", "0"), ("1", "23")]:
            with self.subTest(missing=missing, apt_status=apt_status):
                result, _ = execute(stubs + setup["run"], {
                    "COMPILER_MISSING": missing, "APT_STATUS": apt_status,
                })
                self.assertEqual(result.returncode, int(apt_status))
                if missing == "0":
                    self.assertNotIn("apt-get", result.stdout)
                elif apt_status == "0":
                    self.assertIn("--no-install-recommends g++", result.stdout)
                    self.assertIn("Acquire::http::Timeout=30", result.stdout)
                else:
                    self.assertNotIn("compiler-ready", result.stdout)

    def test_release_qualification_blocks_failed_missing_and_skipped_prerequisites(self):
        jobs = workflow("nightly-ci.yml")["jobs"]
        gate = jobs["trigger-gitlab-release"]
        self.assertTrue({"core-tests", "inference-tests", "rl-tests"} <= set(gate["needs"]))
        steps = gate["steps"]
        qualify = next(step for step in steps if step.get("name") == "Verify release qualification")
        trigger = next(step for step in steps if step.get("name") == "Trigger GitLab pipeline")
        self.assertLess(steps.index(qualify), steps.index(trigger))
        environment = {"RELEASE": "true", "RUN_TESTS": "true"}
        results = {job: {"result": "success"} for job in gate["needs"]}
        results["manual-release-approval"]["result"] = "skipped"

        def check(values, **modes):
            return execute(qualify["run"], {**environment, **modes, "RESULTS": json.dumps(values)})[0]

        self.assertEqual(check(results).returncode, 0)
        for job in gate["needs"]:
            if job in {"manual-release-approval", "notify-slack-start"}:
                continue
            for conclusion in ["failure", "cancelled", "skipped", None]:
                changed = dict(results)
                if conclusion is None:
                    del changed[job]
                else:
                    changed[job] = {"result": conclusion}
                with self.subTest(job=job, conclusion=conclusion):
                    self.assertNotEqual(check(changed).returncode, 0)
        disabled = {**results, "inference-tests": {"result": "skipped"}, "rl-tests": {"result": "skipped"}}
        self.assertEqual(check(disabled, RUN_TESTS="false").returncode, 0)
        disabled["core-tests"] = {"result": "skipped"}
        self.assertNotEqual(check(disabled, RUN_TESTS="false").returncode, 0)
        for modes in [{"RELEASE": ""}, {"RUN_TESTS": ""}, {"RUN_TESTS": "unknown"}]:
            self.assertNotEqual(check(results, **modes).returncode, 0)

    def test_slack_failure_exception_applies_only_to_release_qualification(self):
        jobs = workflow("nightly-ci.yml")["jobs"]
        for phase, job_name in [("release", "trigger-gitlab-release"), ("final", "nightly-status")]:
            results = {job: {"result": "success"} for job in jobs[job_name]["needs"]}
            for conclusion in ["failure", "cancelled"]:
                with self.subTest(phase=phase, conclusion=conclusion):
                    changed = {**results, "notify-slack-start": {"result": conclusion}}
                    environment = {
                        "RELEASE": "true", "RUN_TESTS": "true",
                        "RESULTS": json.dumps(changed),
                    }
                    script = f"bash .github/scripts/check-nightly-results.sh {phase}"
                    result, _ = execute(script, environment)
                    self.assertEqual(result.returncode, 0 if phase == "release" else 1, result.stderr)
                    for required in ["core-tests", "manual-release-approval"]:
                        with self.subTest(required=required):
                            failed = {**changed, required: {"result": conclusion}}
                            result, _ = execute(script, {**environment, "RESULTS": json.dumps(failed)})
                            self.assertNotEqual(result.returncode, 0)

    def test_release_handoff_rejects_missing_artifact_metadata_before_posting(self):
        job = workflow("nightly-ci.yml")["jobs"]["trigger-gitlab-release"]
        trigger = next(step for step in job["steps"] if step.get("name") == "Trigger GitLab pipeline")
        script = "curl() { echo posted >&2; echo '{\"id\":123,\"status\":\"pending\"}'; }\n" + trigger["run"]
        environment = {name: "test-value" for name in trigger["env"]}
        environment.update({
            "GITLAB_TRIGGER_URL": "https://gitlab.invalid/trigger",
            "GITHUB_SHA": "a" * 40, "GITHUB_RUN_ID": "123",
        })
        required = [
            "ARTIFACTORY_WHEEL_REPO", "ARTIFACTORY_PATH", "NGC_STAGING_ORG",
            "NIGHTLY_TAG", "WHEEL_VERSION", "CRATE_VERSION", "HELM_CHART_VERSION",
            "STAGED_CONTAINERS", "STAGED_CRATES", "STAGED_HELM",
        ]
        with tempfile.TemporaryDirectory() as directory:
            environment["GITHUB_STEP_SUMMARY"] = str(Path(directory) / "summary")
            result, values = execute(script, environment)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(values["artifacts"], "wheel,container,crate,helm")
            self.assertIn("posted", result.stderr)
            for name in required:
                with self.subTest(name=name):
                    result, _ = execute(script, {**environment, name: ""})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn("posted", result.stderr)

    def test_release_authorization_still_requires_the_current_attempt(self):
        gate = workflow("nightly-ci.yml")["jobs"]["trigger-gitlab-release"]
        self.assertIn("needs.manual-release-approval.outputs.approved_attempt == github.run_attempt", gate["if"])
        self.assertIn("github.event_name == 'schedule' && github.run_attempt == '1'", gate["if"])

    def test_release_approval_waits_for_every_job_the_handoff_requires(self):
        jobs = workflow("nightly-ci.yml")["jobs"]
        approval = jobs["manual-release-approval"]
        handoff = set(jobs["trigger-gitlab-release"]["needs"]) - {"manual-release-approval", "notify-slack-start"}
        # "Re-run failed jobs" reruns only the failed jobs and their dependents.
        self.assertLessEqual(handoff, set(approval["needs"]))
        condition = approval["if"]
        self.assertTrue(condition.startswith("${{ !cancelled() &&"), condition)
        self.assertIn("inputs.skip_gitlab_pipeline != true", condition)
        self.assertIn("(github.event_name != 'schedule' || github.run_attempt != '1')", condition)
        tests_only = re.search(r"\(needs\.preflight\.outputs\.run_tests != 'true' \|\|.*?\)\) &&", condition, re.S)
        self.assertIsNotNone(tests_only, condition)
        always = condition.replace(tests_only.group(0), "")
        results = {job: {"result": "success"} for job in handoff}
        for job in sorted(handoff - {"preflight"}):
            for run_tests, text in [("false", always), ("true", condition)]:
                environment = {
                    "RELEASE": "true", "RUN_TESTS": run_tests,
                    "RESULTS": json.dumps({**results, job: {"result": "skipped"}}),
                }
                result, _ = execute("bash .github/scripts/check-nightly-results.sh release", environment)
                with self.subTest(job=job, run_tests=run_tests):
                    self.assertEqual(result.returncode != 0, f"needs.{job}.result == 'success'" in text)

    def test_jobs_read_only_the_jobs_they_need(self):
        for path in sorted(WORKFLOWS.glob("*.y*ml")):
            jobs = workflow(path.name)["jobs"]
            graph = {}
            for name, job in jobs.items():
                needs = job.get("needs", [])
                graph[name] = {needs} if isinstance(needs, str) else set(needs)
                used = set(re.findall(r"needs\.([A-Za-z0-9_-]+)\.", json.dumps(job)))
                with self.subTest(workflow=path.name, job=name):
                    self.assertLessEqual(graph[name], set(jobs))
                    self.assertLessEqual(used, graph[name])
            with self.subTest(workflow=path.name):
                tuple(graphlib.TopologicalSorter(graph).static_order())

    def test_rerun_triggers_gitlab_at_most_once_per_run(self):
        job = workflow("nightly-ci.yml")["jobs"]["trigger-gitlab-release"]
        self.assertEqual(job["permissions"]["actions"], "read")
        steps = job["steps"]
        guard = next(step for step in steps if step.get("id") == "earlier")
        trigger = next(step for step in steps if step.get("id") == "trigger")
        slack = next(step for step in steps if step.get("name") == "Post GitLab trigger reply on Slack thread")
        self.assertLess(steps.index(guard), steps.index(trigger))
        self.assertEqual(guard["if"], "github.run_attempt != '1'")
        self.assertEqual(guard["env"]["TRIGGER_JOB_NAME"], job["name"])
        self.assertEqual(guard["env"]["TRIGGER_STEP_NAME"], trigger["name"])
        for step in [trigger, slack]:
            self.assertIn("steps.earlier.outputs.handed_off != 'true'", step["if"])
        mock = (
            'curl() { local url="${!#}"; [ -z "${FAIL}" ] || return 22; [ -z "${BAD}" ] || { echo "${BAD}"; return; }\n'
            '  cat "${PAGES}/${url##*page=}" 2>/dev/null || echo \'{"total_count": 0, "jobs": []}\'; }\n'
        )

        def record(name, attempt, posted):
            return {"name": name, "run_attempt": attempt,
                    "steps": [] if posted is None else [{"name": trigger["name"], "conclusion": posted}]}

        def check(jobs, attempt=3, fail=False, bad=""):
            with tempfile.TemporaryDirectory() as directory:
                for number, start in enumerate(range(0, len(jobs), 50), start=1):
                    page = {"total_count": len(jobs), "jobs": jobs[start:start + 50]}
                    Path(directory, str(number)).write_text(json.dumps(page))
                environment = {
                    **guard["env"],
                    "GITHUB_API_URL": "https://api.invalid", "GITHUB_REPOSITORY": "ai-dynamo/modelexpress",
                    "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": str(attempt),
                    "PAGES": directory, "FAIL": "1" if fail else "", "BAD": bad,
                }
                return execute(mock + guard["run"], environment)

        filler = [record("Stage crates", attempt, None) for attempt in [1, 2, 3] for _ in range(20)]
        cases = {
            "posted in attempt 1, on page 2": ([*filler, record(job["name"], 1, "success")], "true"),
            "no trigger job": (filler, "false"),
            "earlier trigger skipped or failed": (
                [*filler, record(job["name"], 1, None), record(job["name"], 2, "failure")], "false"),
            "posted only in this attempt": ([*filler, record(job["name"], 3, "success")], "false"),
            "same step name in another job": ([*filler, record("Other job", 1, "success")], "false"),
        }
        for case, (jobs, expected) in cases.items():
            with self.subTest(case=case):
                result, values = check(jobs)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(values.get("handed_off"), expected)
        for failure in [{"fail": True}, {"bad": '{"message": "Server Error"}'}, {"bad": '{"total_count": 1}'}]:
            with self.subTest(failure=failure):
                result, values = check(filler, **failure)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("handed_off", values)


class StageReleaseRcWorkflowTests(unittest.TestCase):
    def test_preflight_accepts_only_a_matching_release_dispatch(self):
        script = workflow("stage-release-rc.yml")["jobs"]["preflight"]["steps"][0]["run"]
        dispatch = {
            "REPOSITORY": "ai-dynamo/modelexpress", "EVENT": "workflow_dispatch",
            "REF": "refs/heads/release/0.8.0", "RELEASE_VERSION": "0.8.0", "RC_ROUND": "0",
        }
        for change, expected in [
            ({}, 0),
            ({"RC_ROUND": "12"}, 0),
            ({"REPOSITORY": "contributor/modelexpress"}, 1),
            ({"EVENT": "push"}, 1),
            ({"REF": "refs/heads/main"}, 1),
            ({"REF": "refs/tags/v0.8.0"}, 1),
            ({"REF": "refs/heads/release/0.8", "RELEASE_VERSION": "0.8"}, 1),
            ({"RELEASE_VERSION": '0.8.0"; id; "'}, 1),
            ({"RC_ROUND": "-1"}, 1),
            ({"RC_ROUND": "2.1"}, 1),
            ({"RC_ROUND": "02"}, 1),
            ({"RC_ROUND": "1234567890"}, 1),
        ]:
            with self.subTest(change=change):
                result, _ = execute(script, {**dispatch, **change})
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_preflight_requires_the_release_version_in_every_manifest(self):
        script = 'cd "$TREE"\n' + workflow("stage-release-rc.yml")["jobs"]["preflight"]["steps"][2]["run"]
        manifests = {
            "Cargo.toml": 'version = "{}"\n',
            "modelexpress_client/python/pyproject.toml": 'version = "{}"\n',
            "helm/Chart.yaml": "version: {}\n",
        }
        for stale in [None, *manifests]:
            with self.subTest(stale=stale), tempfile.TemporaryDirectory() as tree:
                for name, line in manifests.items():
                    path = Path(tree) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(line.format("0.7.0" if name == stale else "0.8.0"))
                result, values = execute(script, {
                    "TREE": tree, "RELEASE_VERSION": "0.8.0", "RC_ROUND": "2",
                    "GITHUB_RUN_ID": "7", "GITHUB_RUN_ATTEMPT": "1",
                })
                if stale:
                    self.assertNotEqual(result.returncode, 0)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(values["container_tag"], "0.8.0-rc.2")
                    self.assertEqual(values["wheel_version"], "0.8.0")
                    self.assertEqual(values["artifactory_path"], "release/0.8.0/rc2")

    def test_helm_chart_waits_for_container_staging(self):
        jobs = workflow("stage-release-rc.yml")["jobs"]
        self.assertIn("stage-containers-ngc", jobs["stage-helm-ngc"]["needs"])

    def test_every_publishing_job_waits_for_the_ops_gate(self):
        jobs = workflow("stage-release-rc.yml")["jobs"]
        self.assertNotIn("manual-release-approval", jobs)
        for name in [
            "build-server-image", "build-wheels", "stage-crates",
            "stage-helm-ngc", "stage-containers-ngc", "trigger-gitlab-release",
        ]:
            with self.subTest(job=name):
                self.assertIn("authorize", jobs[name]["needs"])
                self.assertIn("authorized_attempt == github.run_attempt", jobs[name]["if"])
        self.assertIn("build-server-image", jobs["assemble-server-manifest"]["needs"])

    def test_ops_gate_checks_both_actors_against_the_devops_team(self):
        gate = workflow("stage-release-rc.yml")["jobs"]["authorize"]
        self.assertEqual(gate["environment"], "automated-release")
        check = next(step for step in gate["steps"] if step.get("name") == "Require release-ops team membership")
        self.assertEqual(check["env"]["TEAM"], "devops")
        self.assertIn("github.actor", check["env"]["ACTOR"])
        self.assertIn("github.triggering_actor", check["env"]["TRIGGERING_ACTOR"])

    def test_ops_gate_rejects_non_members_and_api_errors(self):
        gate = workflow("stage-release-rc.yml")["jobs"]["authorize"]
        script = next(
            step["run"] for step in gate["steps"] if step.get("name") == "Require release-ops team membership"
        )
        cases = [
            ("200", '{"state": "active"}', 0),
            ("200", '{"state": "pending"}', 1),
            ("404", '{"message": "Not Found"}', 1),
            ("000", "", 1),
        ]
        for http, body, expected in cases:
            with self.subTest(http=http, body=body), tempfile.TemporaryDirectory() as tmp:
                curl = Path(tmp) / "curl"
                curl.write_text(
                    "#!/bin/sh\n"
                    "while [ $# -gt 0 ]; do [ \"$1\" = -o ] && out=$2; shift; done\n"
                    f"printf '%s' '{body}' > \"$out\"\n"
                    f"printf '%s' '{http}'\n"
                )
                curl.chmod(0o755)
                result, _ = execute(script, {
                    "PATH": f"{tmp}:{os.environ['PATH']}", "RUNNER_TEMP": tmp, "GH_TOKEN": "x",
                    "ORG": "ai-dynamo", "TEAM": "devops", "ACTOR": "alice", "TRIGGERING_ACTOR": "bob",
                })
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_rc_status_requires_every_staging_job(self):
        status = workflow("stage-release-rc.yml")["jobs"]["rc-status"]
        script = status["steps"][0]["run"]
        results = {job: {"result": "success"} for job in status["needs"]}

        def check(values, skip="false"):
            return execute(script, {"RESULTS": json.dumps(values), "SKIP_GITLAB": skip})[0].returncode

        self.assertEqual(check(results), 0)
        for job in status["needs"]:
            for conclusion in ["failure", "cancelled", "skipped"]:
                with self.subTest(job=job, conclusion=conclusion):
                    self.assertNotEqual(check({**results, job: {"result": conclusion}}), 0)
        self.assertEqual(check({**results, "trigger-gitlab-release": {"result": "skipped"}}, skip="true"), 0)


if __name__ == "__main__":
    unittest.main()
