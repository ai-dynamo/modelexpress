# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "inference-gpu-nodes.py"


def node(name, domain, *, gpu=8, rdma=2, mig="all-disabled", product="NVIDIA-A100-SXM4-80GB",
         ready=True, cordoned=False):
    return {
        "metadata": {"name": name, "labels": {
            "agentpool": domain,
            "nvidia.com/gpu.product": product,
            "nvidia.com/mig.config": mig,
        }},
        "spec": {"unschedulable": cordoned},
        "status": {
            "conditions": [{"type": "Ready", "status": "True" if ready else "False"}],
            "allocatable": {"nvidia.com/gpu": str(gpu), "rdma/ib": str(rdma)},
        },
    }


class InferenceGpuNodesTests(unittest.TestCase):
    def discover(self, nodes, placement, size):
        return subprocess.run(
            [sys.executable, str(SCRIPT), placement, str(size)],
            input=json.dumps({"items": nodes}), text=True, capture_output=True,
        )

    def test_multi_node_requires_two_full_gpu_hosts_per_domain(self):
        nodes = [
            node("a1", "domain-a"), node("a2", "domain-a"),
            node("b1", "domain-b"), node("b2", "domain-b", mig="all-1g.10gb"),
            node("c1", "domain-c", rdma=1), node("c2", "domain-c", gpu=1),
            node("d1", "domain-d"), node("d2", "domain-d", ready=False),
            node("e1", "domain-e"), node("e2", "domain-e"),
        ]
        result = self.discover(nodes, "multi-node", 2)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), ["domain-a", "domain-e"])

    def test_rdma_uses_the_cases_host_count_within_one_domain(self):
        nodes = [
            node("a1", "domain-a", rdma=1, mig="all-1g.10gb"),
            node("a2", "domain-a", rdma=1), node("a3", "domain-a", rdma=1),
            node("b1", "domain-b", rdma=1), node("b2", "domain-b", rdma=1),
        ]
        result = self.discover(nodes, "rdma", 3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), ["domain-a"])

    def test_fleet_can_use_multiple_domains_without_rdma(self):
        nodes = [
            node("a1", "domain-a", rdma=0, gpu=8),
            node("b1", "domain-b", rdma=0, gpu=8),
            node("b2", "domain-b", cordoned=True),
            node("b3", "domain-b", product="NVIDIA-H100-80GB-HBM3"),
        ]
        result = self.discover(nodes, "fleet", 15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), ["domain-a", "domain-b"])

    def test_fails_before_rendering_an_empty_selector(self):
        result = self.discover([node("a1", "domain-a"), node("b1", "domain-b")], "multi-node", 2)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("No eligible", result.stderr)
