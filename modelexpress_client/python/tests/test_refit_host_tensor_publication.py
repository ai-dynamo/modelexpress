# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

import pytest
import torch

from modelexpress.nixl_transfer import NIXL_DRAM_MEM_TYPE
from modelexpress_rl import ModelExpressTrainerClient, ModelExpressTrainerConfig, WeightVersionRef
from modelexpress_rl.refit.reshard.rendezvous import build_sources, unwrap_rendezvous_blob
from modelexpress_rl.refit.reshard.transfer_plan import plan_transfer
from modelexpress_rl.refit.reshard.types import CaptureResult, RecordedCopy
from modelexpress_rl.train.adapter import TrainerStagingMode, WeightPayloadFormat
from modelexpress_rl.train.engines.hf import HostHfTensorAdapter
from modelexpress_rl.train.methods.full_tensor import FullTensorNixlPublicationMethod
from modelexpress_rl.train.resources import _TrainerResources


class _Manager:
    agent_name = "trainer-r0"
    listen_port = 19000

    def __init__(self):
        self.registrations = []

    @property
    def nixl_metadata(self):
        return b"registered-metadata" if self.registrations else b""

    def register_tensors(self, tensors):
        self.registrations.append(tensors.copy())
        return self.nixl_metadata


class _HostBuffer(torch.Tensor):
    """A CPU buffer for exercising the manifest without a CUDA allocator."""

    def is_pinned(self, device=None):
        return True


def _adapter():
    manager = _Manager()
    return HostHfTensorAdapter(
        manager=manager, nixl_metadata_endpoint="trainer:19000"
    ), manager


def _stage(adapter, tensors):
    return adapter.stage_shard(
        tensors=tensors,
        staging_mode=TrainerStagingMode.IN_PLACE,
        payload_format=WeightPayloadFormat.FULL_TENSOR,
    )


def test_trainer_client_binds_preexported_host_tensors(monkeypatch):
    manager = _Manager()
    resources = MagicMock(manager=manager, worker_endpoint="trainer:19001")
    monkeypatch.setenv("MX_WORKER_HOST", "trainer")
    monkeypatch.setattr(_TrainerResources, "initialize", lambda **_: resources)
    monkeypatch.setattr(ModelExpressTrainerClient, "_register_worker", lambda _: None)
    publish = MagicMock()
    monkeypatch.setattr(FullTensorNixlPublicationMethod, "publish", publish)
    trainer = ModelExpressTrainerClient.initialize(
        ModelExpressTrainerConfig(
            model_name="test/model",
            device_id=0,
            staging_mode=TrainerStagingMode.IN_PLACE,
            payload_format=WeightPayloadFormat.FULL_TENSOR,
            preexported_host_tensors=True,
        )
    )
    try:
        tensor = torch.ones((4, 8), dtype=torch.bfloat16).as_subclass(_HostBuffer)
        metadata = trainer.bind_tensors({"weight": tensor})
        assert metadata.logical_shard_id == trainer.logical_shard_id
        assert not manager.registrations
        version = WeightVersionRef("v1")
        trainer.publish_version(version=version)
        assert len(manager.registrations) == 1
        assert publish.call_args.kwargs["version"] == version
        assert publish.call_args.kwargs["staged"].metadata.tensor_count == 1
    finally:
        trainer.close()


def test_publishes_complete_hf_tensor_at_registered_host_address():
    adapter, manager = _adapter()
    name = "model.layers.0.self_attn.q_proj.weight"
    tensor = torch.ones((4, 8), dtype=torch.bfloat16).as_subclass(_HostBuffer)
    logical_id = adapter.bind_tensors({name: tensor})

    assert logical_id == adapter.bind_tensors({name: tensor.clone()})
    assert not manager.registrations

    staged = _stage(adapter, {name: tensor})
    payload = unwrap_rendezvous_blob(staged.metadata.data)
    assert payload.agent_metadata == b"registered-metadata"
    assert staged.metadata.total_bytes == 64
    (published,) = payload.tensors
    assert published.name == name
    assert tuple(published.full_shape) == (4, 8)
    (shard,) = published.shards
    assert shard.addr == tensor.data_ptr()
    assert tuple(shard.shard_offset) == (0, 0)
    assert tuple(shard.shape) == (4, 8)
    assert shard.memory_type == NIXL_DRAM_MEM_TYPE

    tensor.fill_(2)
    assert _stage(adapter, {name: tensor}).metadata == staged.metadata
    assert len(manager.registrations) == 1
    with pytest.raises(ValueError, match="address"):
        _stage(adapter, {name: tensor.clone()})


def test_rejects_unpinned_sources_before_registration():
    adapter, manager = _adapter()
    tensors = {"weight": torch.ones((2, 4), dtype=torch.bfloat16)}
    adapter.bind_tensors(tensors)
    with pytest.raises(ValueError, match="pinned"):
        _stage(adapter, tensors)
    assert not manager.registrations


@pytest.mark.parametrize("rank", [0, 1])
def test_published_hf_tensor_supplies_only_the_rollout_tp_slice(rank):
    adapter, _ = _adapter()
    tensors = {"weight": torch.ones((4, 8), dtype=torch.bfloat16).as_subclass(_HostBuffer)}
    adapter.bind_tensors(tensors)
    manifest = unwrap_rendezvous_blob(_stage(adapter, tensors).metadata.data)
    sources, _, _ = build_sources(manifest.tensors, session_to_memory={})
    capture = CaptureResult(
        copies=[
            RecordedCopy(
                src_name="weight",
                op_chain=(("narrow", (0, rank * 2, 2), {}),),
                param_name="local_weight",
                dest_offset=0,
                dest_shape=(2, 8),
                dest_stride=(8, 1),
                dest_dtype=torch.bfloat16,
            )
        ]
    )

    plan = plan_transfer(capture, sources)
    assert not plan.fallback
    assert not plan.full_pulls
    (read,) = plan.segments
    assert (read.src_byte, read.dst_byte, read.nbytes) == (rank * 32, 0, 32)


@pytest.mark.parametrize("second_offset", [8, 12], ids=["overlapping", "adjacent"])
def test_coalesces_host_registration_without_changing_manifest(second_offset):
    adapter, manager = _adapter()
    storage = torch.arange(32, dtype=torch.bfloat16).as_subclass(_HostBuffer)
    tensors = {
        "first": storage[4:12],
        "second": storage[second_offset:20],
        "third": storage[24:],
    }
    adapter.bind_tensors(tensors)

    staged = _stage(adapter, tensors)

    ranges = [(view.data_ptr(), view.nbytes) for view in manager.registrations[0].values()]
    assert ranges == [(tensors["first"].data_ptr(), 32), (tensors["third"].data_ptr(), 16)]
    records = unwrap_rendezvous_blob(staged.metadata.data).tensors
    assert {record.name: record.shards[0].addr for record in records} == {
        name: tensor.data_ptr() for name, tensor in tensors.items()
    }


def test_mixed_dtype_views_register_in_bytes_and_preserve_hf_layout():
    adapter, manager = _adapter()
    storage = torch.arange(48, dtype=torch.uint8).as_subclass(_HostBuffer)
    tensors = {
        "half": storage[4:12].view(torch.float16),
        "single": storage[12:28].view(torch.float32),
        "bf16": storage[28:36].view(torch.bfloat16),
    }
    adapter.bind_tensors(tensors)
    manifest = unwrap_rendezvous_blob(_stage(adapter, tensors).metadata.data)

    (region,) = manager.registrations[0].values()
    assert (region.data_ptr(), region.nbytes) == (storage.data_ptr() + 4, 32)
    for entry in manifest.tensors:
        source = tensors[entry.name]
        assert entry.dtype == str(source.dtype)
        assert entry.elsize == source.element_size()
        assert entry.full_shape == tuple(source.shape)
        assert entry.shards[0].addr == source.data_ptr()
