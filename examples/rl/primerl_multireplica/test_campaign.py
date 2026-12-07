# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from campaign import environment, runtime_tools, validate_hosts, validate_node
from collect import compare, quantile, report
from topology import topology
from kubernetes import manifests


class EnvironmentTest(unittest.TestCase):
    def test_global_nonblocking_setting_does_not_reach_framework(self):
        with patch.dict(os.environ, {"NCCL_COMM_BLOCKING": "0"}):
            result = environment(
                {
                    "runtime": {
                        "python": "/env/bin/python",
                        "environment": {"MX_NCCL_REFIT_PIPELINE_DEPTH": "1"},
                    }
                }
            )
        self.assertNotIn("NCCL_COMM_BLOCKING", result)
        self.assertEqual(result["MX_NCCL_REFIT_PIPELINE_DEPTH"], "1")

    def test_runtime_tools_take_precedence_over_submitter_path(self):
        with patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True):
            result = environment(
                {
                    "runtime": {
                        "python": "/env/bin/python",
                        "environment": {"CUDA_HOME": "/cuda"},
                    }
                }
            )
        self.assertEqual(result["PATH"], "/env/bin:/cuda/bin:/usr/bin")

    def test_missing_runtime_tool_fails_before_worker_launch(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaisesRegex(ValueError, "ninja"):
                runtime_tools({"PATH": empty})


class TopologyTest(unittest.TestCase):
    def test_packed(self):
        for replicas in (1, 2, 4):
            t = topology(replicas)
            self.assertEqual(t["nodes"], 3)
            self.assertEqual(t["active_gpus"], 8 + 4 * replicas)
            self.assertEqual(
                [r["rank_offset"] for r in t["replica_processes"]],
                list(range(0, 4 * replicas, 4)),
            )
            self.assertTrue(all(r["internal_dp"] == 1 for r in t["replica_processes"]))

    def test_isolated_and_memory_fallback(self):
        self.assertEqual(topology(4, isolated=True)["allocated_gpus"], 40)
        self.assertEqual(topology(4, trainers=16)["allocated_gpus"], 32)

    def test_smoke(self):
        for replicas in (1, 2, 4):
            t = topology(replicas, 4, 4 // replicas, smoke=True)
            self.assertEqual(t["active_gpus"], 8)
            self.assertEqual(t["nodes"], 1)

    def test_reject_overcommitted_smoke(self):
        with self.assertRaises(ValueError):
            topology(4, 4, 2, smoke=True)

    def test_four_gpu_nodes_have_disjoint_in_range_assignments(self):
        for replicas in (1, 2, 4):
            for trainers in (8, 16):
                t = topology(replicas, trainers, gpus_per_node=4)
                self.assertEqual(t["nodes"], trainers // 4 + replicas)
                self.assertEqual(t["allocated_gpus"], trainers + 4 * replicas)
                rows = t["trainer_processes"] + t["replica_processes"]
                slots = [(r["node"], g) for r in rows for g in r["gpus"]]
                self.assertEqual(len(slots), len(set(slots)))
                self.assertTrue(all(0 <= g < 4 for _, g in slots))

    def test_four_gpu_smoke_separates_trainers_and_replicas(self):
        for replicas in (2, 4):
            t = topology(replicas, 4, 4 // replicas, smoke=True, gpus_per_node=4)
            self.assertEqual(t["nodes"], 2)
            self.assertEqual(t["allocated_gpus"], 8)
            self.assertEqual(t["trainer_processes"][0]["node"], 0)
            self.assertTrue(all(r["node"] == 1 for r in t["replica_processes"]))
            self.assertEqual(
                sorted(g for r in t["replica_processes"] for g in r["gpus"]),
                [0, 1, 2, 3],
            )

    def test_reject_unsupported_node_size(self):
        with self.assertRaisesRegex(ValueError, "gpus_per_node"):
            topology(2, gpus_per_node=2)


class NodeIdentityTest(unittest.TestCase):
    def test_bad_host_list_fails_before_launch(self):
        for hosts in (None, [], ["a"], ["a", "a"], ["a", "bad host"]):
            with self.subTest(hosts=hosts), self.assertRaises(ValueError):
                validate_hosts(hosts, 2)

    def test_rank_and_run_id_must_be_valid(self):
        plan = dict(
            hosts=["trainer", "rollout"], topology={"nodes": 2}, harness_sha256={}
        )
        validate_node(plan, 1, "smoke-r2-001")
        for rank, run_id in ((-1, "run"), (2, "run"), (0, "../run")):
            with self.subTest(rank=rank, run_id=run_id), self.assertRaises(ValueError):
                validate_node(plan, rank, run_id)

    def test_changed_harness_is_rejected(self):
        plan = dict(
            hosts=["node"], topology={"nodes": 1}, harness_sha256={"driver.py": "wrong"}
        )
        with self.assertRaisesRegex(ValueError, "Harness changed"):
            validate_node(plan, 0, "test")


class KubernetesTest(unittest.TestCase):
    def setUp(self):
        self.options = dict(
            image="registry/image@sha256:" + "a" * 64,
            run_id="test-r2",
            namespace="kavin",
            shared_pvc="owned-runs",
            model_pvc="shared-model-cache",
            campaign_root="/shared/test",
        )
        self.plan = dict(
            scheduler="kubernetes",
            topology=topology(2, 4, 2, smoke=True, gpus_per_node=4),
            output="/shared/test/runs/arm1",
            conversion_dir="/shared/test/conversion/qwen",
            model="/models-cache/qwen",
            runtime={"python": "/shared/test/runtime/venv/bin/python"},
            hosts=[
                "test-r2-0.test-r2.kavin.svc.cluster.local",
                "test-r2-1.test-r2.kavin.svc.cluster.local",
            ],
            coordinator_port=18080,
            timeout_s=900,
        )

    def test_pods_use_distinct_ranks_and_protected_mounts(self):
        result = manifests(self.plan, **self.options)
        pods = result["items"][1:]
        self.assertEqual(len(pods), 2)
        for rank, pod in enumerate(pods):
            spec = pod["spec"]
            worker = spec["containers"][0]
            self.assertIn(str(rank), worker["command"])
            self.assertEqual(worker["resources"]["requests"]["nvidia.com/gpu"], "4")
            self.assertEqual(
                spec["nodeSelector"]["cloud.google.com/gke-nodepool"],
                "customer-gpu-o7v",
            )
            self.assertEqual(
                len(
                    spec["affinity"]["podAntiAffinity"][
                        "requiredDuringSchedulingIgnoredDuringExecution"
                    ]
                ),
                1,
            )
            mounts = {m["mountPath"]: m for m in worker["volumeMounts"]}
            self.assertTrue(mounts["/models-cache"]["readOnly"])
            self.assertTrue(mounts["/shared/test/runtime"]["readOnly"])
            self.assertFalse(mounts[self.plan["output"]]["readOnly"])
            self.assertFalse(spec["automountServiceAccountToken"])
            self.assertTrue(worker["securityContext"]["readOnlyRootFilesystem"])
            self.assertEqual(worker["workingDir"], self.plan["output"])
            self.assertIn("/tmp", mounts)
            self.assertIn("/root/.cache", mounts)
            self.assertEqual(spec["restartPolicy"], "Never")

    def test_private_checkpoint_uses_one_volume_with_read_only_bind_mount(self):
        options = dict(
            self.options, model_pvc="owned-runs", model_subpath="test/runs/models/qwen"
        )
        for pod in manifests(self.plan, **options)["items"][1:]:
            spec = pod["spec"]
            claims = [v for v in spec["volumes"] if "persistentVolumeClaim" in v]
            self.assertEqual(len(claims), 1)
            self.assertFalse(claims[0]["persistentVolumeClaim"].get("readOnly", False))
            mounts = {m["mountPath"]: m for m in spec["containers"][0]["volumeMounts"]}
            self.assertEqual(mounts["/models-cache"]["name"], "shared")
            self.assertEqual(
                mounts["/models-cache"]["subPath"], "test/runs/models/qwen"
            )
            self.assertTrue(mounts["/models-cache"]["readOnly"])
            self.assertEqual(mounts[self.plan["output"]]["subPath"], "test/runs/arm1")
            self.assertFalse(mounts[self.plan["output"]]["readOnly"])
            self.assertNotIn("/shared/test/runs", mounts)

    def test_private_checkpoint_must_be_scoped_to_its_campaign(self):
        for subpath in (
            None,
            "test/runs",
            "other/models/qwen",
            "test/runs/models/../../arm1",
            "/test/models/qwen",
        ):
            with self.subTest(subpath=subpath), self.assertRaises(ValueError):
                manifests(
                    self.plan,
                    **dict(self.options, model_pvc="owned-runs", model_subpath=subpath),
                )
        with self.assertRaises(ValueError):
            manifests(self.plan, **dict(self.options, model_subpath="test/models/qwen"))
        with self.assertRaises(ValueError):
            manifests(dict(self.plan, model="/models-cache/../private"), **self.options)

    def test_mutable_image_and_wrong_identity_are_rejected(self):
        for change in (
            {"image": "registry/image:latest"},
            {"run_id": "../bad"},
            {"run_id": "different"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                manifests(self.plan, **dict(self.options, **change))

    def test_writable_paths_cannot_escape_campaign(self):
        for field, value in (
            ("output", "/shared/other/run"),
            ("conversion_dir", "/shared/test/conversion/../../other"),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                manifests(dict(self.plan, **{field: value}), **self.options)


class CollectionTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.left, self.right = self.root / "m2n", self.root / "nixl"
        for directory, transport in ((self.left, "nccl_m2n"), (self.right, "nixl")):
            directory.mkdir()
            plan = dict(
                topology=topology(2, 4, 2, smoke=True),
                model_config_sha256="model",
                model_snapshot="snapshot",
                seed=1729,
                updates=3,
                sequence_length=16,
                trainer_ep=1,
                receive_buffer_bytes=512,
                runtime={"sources": "same"},
                verify=True,
                transport=transport,
                warmup=1,
                harness_sha256={"driver.py": "same"},
            )
            self.put(directory, "resolved-plan.json", plan)
            self.put(directory, "execution.json", {"status": "COMPLETED"})
            for rank in range(4):
                self.put(
                    directory,
                    f"trainer-{rank}.json",
                    [
                        dict(step=s, source_sha256=f"source-{s}", trainer_local_s=s + 2)
                        for s in range(3)
                    ],
                )
            oracle = dict(
                text="hello", logprobs=dict(tokens=["hello"], token_logprobs=[-0.2])
            )
            self.put(
                directory,
                "receiver.json",
                [
                    dict(
                        step=s,
                        fleet_ready_s=s + 1,
                        lifecycle_s=s + 0.5,
                        phases=dict(
                            pause=[0.1, 0.2],
                            transfer=[s + 0.1, s + 0.2],
                            resume=[0.1, 0.1],
                        ),
                        oracle=[copy.deepcopy(oracle), copy.deepcopy(oracle)],
                    )
                    for s in range(3)
                ],
            )

    def put(self, directory, name, value):
        (directory / name).write_text(json.dumps(value))

    def mutate(self, directory, name, function):
        data = json.loads((directory / name).read_text())
        function(data)
        self.put(directory, name, data)

    def test_accept_matching_sources_and_forward(self):
        self.assertEqual(compare(self.left, self.right)["status"], "PASS")

    def test_missing_replica_is_failure(self):
        self.mutate(self.left, "receiver.json", lambda d: d[1]["oracle"].pop())
        with self.assertRaises(ValueError):
            compare(self.left, self.right)

    def test_changed_source_is_failure(self):
        self.mutate(
            self.left, "trainer-0.json", lambda d: d[1].update(source_sha256="wrong")
        )
        with self.assertRaises(ValueError):
            compare(self.left, self.right)

    def test_different_cohorts_are_rejected(self):
        self.mutate(self.left, "resolved-plan.json", lambda d: d.update(warmup=0))
        with self.assertRaisesRegex(ValueError, "warmup"):
            compare(self.left, self.right)

    def test_duplicate_update_is_rejected(self):
        self.mutate(self.left, "receiver.json", lambda d: d[1].update(step=0))
        with self.assertRaisesRegex(ValueError, "duplicated receiver update"):
            compare(self.left, self.right)

    def test_empty_oracle_does_not_prove_correctness(self):
        for directory in (self.left, self.right):
            self.mutate(
                directory,
                "receiver.json",
                lambda rows: [
                    result.update(logprobs=dict(tokens=[], token_logprobs=[]))
                    for row in rows
                    for result in row["oracle"]
                ],
            )
        with self.assertRaisesRegex(ValueError, "no complete token oracle"):
            compare(self.left, self.right)

    def test_stale_inference_is_failure(self):
        self.mutate(
            self.left,
            "receiver.json",
            lambda d: d[1]["oracle"][1]["logprobs"].update(token_logprobs=[-0.3]),
        )
        with self.assertRaises(ValueError):
            compare(self.left, self.right)

    def test_failure_not_reported_as_perf(self):
        self.put(self.left, "execution.json", {"status": "FAILED"})
        with self.assertRaises(ValueError):
            report([self.left, self.right], self.root / "bad")

    def test_fleet_not_double_counted(self):
        report([self.left, self.right], self.root / "out")
        import csv

        with (self.root / "out" / "summary.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row["count"] == "2" for row in rows))
        self.assertEqual(quantile([2, 3], 0.95), 2.95)


if __name__ == "__main__":
    unittest.main()
