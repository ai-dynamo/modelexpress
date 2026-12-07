# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render a fresh, bounded GB200 campaign; submit with kubectl --context explicitly."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re

from campaign import validate_hosts


def manifests(
    plan,
    *,
    image,
    run_id,
    namespace,
    shared_pvc,
    model_pvc,
    campaign_root,
    model_subpath=None,
):
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,38}[a-z0-9])?", run_id):
        raise ValueError("Use a DNS-safe run ID of at most 40 characters")
    if not re.fullmatch(r"[^\s]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("Use an immutable image digest")
    if plan.get("scheduler") != "kubernetes" or plan["topology"]["gpus_per_node"] != 4:
        raise ValueError("This deployment requires a four-GPU Kubernetes plan")
    root = PurePosixPath(campaign_root)
    if (
        not root.is_absolute()
        or root.parent != PurePosixPath("/shared")
        or ".." in root.parts
    ):
        raise ValueError("Campaign root must be a dedicated directory below /shared")
    # Each node reads identical immutable sources and writes only campaign output.
    for value, parent in (
        (plan["output"], root / "runs"),
        (plan["conversion_dir"], root / "conversion"),
    ):
        path = PurePosixPath(value)
        if ".." in path.parts or not path.is_relative_to(parent) or path == parent:
            raise ValueError(f"Path must be below {parent}: {path}")
    model_path = PurePosixPath(plan["model"])
    if ".." in model_path.parts or not model_path.is_relative_to("/models-cache"):
        raise ValueError("Model must use the read-only model cache mount")
    model_mount = {"name": "models", "mountPath": "/models-cache", "readOnly": True}
    volumes = [{"name": "shared", "persistentVolumeClaim": {"claimName": shared_pvc}}]
    if model_pvc == shared_pvc:
        if model_subpath is None:
            raise ValueError("A checkpoint on the output PVC requires --model-subpath")
        path = PurePosixPath(model_subpath)
        parents = (
            PurePosixPath(root.name) / "models",
            PurePosixPath(root.name) / "runs/models",
        )
        if ".." in path.parts or not any(
            path.is_relative_to(parent) and path != parent for parent in parents
        ):
            raise ValueError(
                "Model subpath must name a checkpoint below the campaign's models directory"
            )
        model_mount.update(name="shared", subPath=str(path))
    else:
        if model_subpath is not None:
            raise ValueError(
                "--model-subpath is only supported for a checkpoint on the output PVC"
            )
        volumes.append(
            {
                "name": "models",
                "persistentVolumeClaim": {"claimName": model_pvc, "readOnly": True},
            }
        )
    hosts = [
        f"{run_id}-{n}.{run_id}.{namespace}.svc.cluster.local"
        for n in range(plan["topology"]["nodes"])
    ]
    validate_hosts(plan.get("hosts"), len(hosts))
    if plan["hosts"] != hosts:
        raise ValueError(
            "Prepared hosts do not match the deployment's ordered pod DNS names"
        )
    labels = {
        "app.kubernetes.io/part-of": "nccl-m2n",
        "owner": "gb200-execution",
        "campaign": run_id,
    }
    items = [
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": run_id, "namespace": namespace, "labels": labels},
            "spec": {
                "clusterIP": "None",
                "publishNotReadyAddresses": True,
                "selector": labels,
                "ports": [{"name": "coordinator", "port": plan["coordinator_port"]}],
            },
        }
    ]
    for rank in range(len(hosts)):
        name = f"{run_id}-{rank}"
        mounts = []
        for path, readonly in (
            (root / "runtime", True),
            (PurePosixPath(plan["output"]), False),
            (PurePosixPath(plan["conversion_dir"]), False),
        ):
            mounts.append(
                {
                    "name": "shared",
                    "mountPath": str(path),
                    "subPath": str(path.relative_to("/shared")),
                    "readOnly": readonly,
                }
            )
        mounts.extend(
            [
                model_mount,
                {"name": "shm", "mountPath": "/dev/shm"},
                {"name": "tmp", "mountPath": "/tmp"},
                {"name": "cache", "mountPath": "/root/.cache"},
            ]
        )
        resources = {
            "nvidia.com/gpu": "4",
            "networking.gke.io.networks/rdma-0": "1",
            "networking.gke.io.networks/rdma-0.IP": "1",
        }
        items.append(
            {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {
                    "name": name,
                    "namespace": namespace,
                    "labels": labels,
                    "annotations": {
                        "networking.gke.io/default-interface": "eth0",
                        "networking.gke.io/interfaces": json.dumps(
                            [
                                {"interfaceName": "eth0", "network": "default"},
                                {"interfaceName": "rdma0", "network": "rdma-0"},
                            ]
                        ),
                    },
                },
                "spec": {
                    "hostname": name,
                    "subdomain": run_id,
                    "restartPolicy": "Never",
                    "automountServiceAccountToken": False,
                    "activeDeadlineSeconds": plan["timeout_s"] + 900,
                    "terminationGracePeriodSeconds": 45,
                    "nodeSelector": {
                        "cloud.google.com/gke-nodepool": "customer-gpu-o7v",
                        "kubernetes.io/arch": "arm64",
                    },
                    "tolerations": [
                        {
                            "key": "nvidia.com/gpu",
                            "operator": "Equal",
                            "value": "present",
                            "effect": "NoSchedule",
                        },
                        {
                            "key": "kubernetes.io/arch",
                            "operator": "Equal",
                            "value": "arm64",
                            "effect": "NoSchedule",
                        },
                    ],
                    "affinity": {
                        "podAntiAffinity": {
                            "requiredDuringSchedulingIgnoredDuringExecution": [
                                {
                                    "labelSelector": {"matchLabels": labels},
                                    "topologyKey": "kubernetes.io/hostname",
                                }
                            ]
                        }
                    },
                    "containers": [
                        {
                            "name": "campaign",
                            "image": image,
                            "workingDir": plan["output"],
                            "command": [
                                plan["runtime"]["python"],
                                str(
                                    root
                                    / "runtime/source/mx/examples/rl/primerl_multireplica/campaign.py"
                                ),
                                "node",
                                str(
                                    PurePosixPath(plan["output"]) / "resolved-plan.json"
                                ),
                                "--node-rank",
                                str(rank),
                                "--run-id",
                                run_id,
                            ],
                            "env": [{"name": "PYTHONUNBUFFERED", "value": "1"}],
                            "securityContext": {
                                "capabilities": {"add": ["IPC_LOCK"]},
                                "readOnlyRootFilesystem": True,
                            },
                            "resources": {
                                "requests": dict(resources, cpu="32", memory="256Gi"),
                                "limits": dict(resources, cpu="96", memory="600Gi"),
                            },
                            "volumeMounts": mounts,
                        }
                    ],
                    "volumes": [
                        *volumes,
                        {
                            "name": "shm",
                            "emptyDir": {"medium": "Memory", "sizeLimit": "64Gi"},
                        },
                        {"name": "tmp", "emptyDir": {"sizeLimit": "40Gi"}},
                        {"name": "cache", "emptyDir": {"sizeLimit": "40Gi"}},
                    ],
                },
            }
        )
    return {"apiVersion": "v1", "kind": "List", "items": items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    for name in (
        "image",
        "run-id",
        "namespace",
        "shared-pvc",
        "model-pvc",
        "campaign-root",
    ):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument(
        "--model-subpath",
        help="Private checkpoint subpath when model and output PVC are the same",
    )
    args = parser.parse_args()
    values = vars(args)
    plan = json.loads(values.pop("plan").read_text())
    print(json.dumps(manifests(plan, **values), indent=2))


if __name__ == "__main__":
    main()
