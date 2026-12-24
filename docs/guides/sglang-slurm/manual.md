<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Choose the weight installation path

[Run the Slurm examples](README.md) · [Measure and validate](validation.md)

**Who reads storage?** Automatic admission elects a job. Manual mode lets
you choose a source and list its rank endpoints. **How does a target install
weights?** The default replays HF inputs through SGLang. Set the JSON boolean
`optimized_install` to request a faster path where the layout permits it.

## What actually runs

1. During disk loading the source observes real HF tensors before SGLang
   mutates them. Ranks keep disjoint slices in registered host memory.
   They publish names, shapes, types, domains and locations. MX coordinates
   reads. It never relays the weight payload through Redis.
2. A native receiver reconstructs a stream of complete HF inputs in bounded
   buffers. SGLang applies its own sharding, fusion and postprocessing.
   This path is useful when preserving the engine's loader is important.
3. For eligible **dense** models, [the selective planner](../../../modelexpress_client/python/modelexpress/engines/sglang/selective_install.py)
   runs the loader on a metadata-only model with [lazy checkpoint weights](../../../modelexpress_client/python/modelexpress_rl/refit/reshard/geometry.py).
   Recorded copies tell MX which source slices map to each real destination.
   Ranks validate the plan **before** the direct reads start. This trace
   does not run concurrently with its own weight transfer.
4. For **MoE and quantized** inputs, [the SGLang adapter](../../../modelexpress_client/python/modelexpress/engines/sglang/cross_topology.py)
   checks expert callbacks, tensor shapes, packing and scales. It can request
   only local expert rows and write compatible fused buffers. A frozen
   snapshot can skip additional target transformations. These paths do
   not depend on the dense lazy trace. With supported selective batches,
   `prefetch` overlaps a future read with the current installation.
5. An ineligible ordinary HF plan can fall back to native installation over
   MX for the whole TP group. Explicit frozen snapshots require compatible
   inventory. Treat a failed read or partial install as a failed launch.
   Restart the entire replica with clean processes.

## Options accepted by automatic admission

Put these fields in `MX_P2P_CROSS_TOPOLOGY`. Use real JSON booleans and
identical settings on every rank of one replica. Automatic candidates can
supply receiver options even if elected to read storage. Do not add manual
fields to this JSON when `MX_CROSSTOP=1`.

| Field | Default | Effect |
|---|---|---|
| `optimized_install` | `false` | Try direct dense placement or selective expert reads. Check the actual route in logs. |
| `verify_checksums` | `false` | Verify reconstructed shards. Forces native installation for ordinary HF inputs. Use a separate correctness run. |
| `prefetch` | `false` | Pipeline two windows for eligible selective expert batches. Large inputs may still run synchronously. |
| `batch_scales` | `false` | Batch scalar scale writes on eligible NVFP4 fused expert layouts. |
| `max_staging_bytes` | 2 GiB | Per rank. Source capture needs room for its retained share. Target receive windows need room for the largest input. The limit excludes existing engine buffers. |
| `max_batch_bytes` | 64 MiB | Requested batch size. A single input may be larger within the staging limit. |
| `max_batch_descriptors` | 4,096 | Descriptor limit per read set, from 1 to 65,536. |
| `max_manifest_bytes` | 256 MiB auto, 8 MiB manual | Limit for a worker manifest. Maximum 256 MiB. Raise it for large manual runs. |

Byte values in JSON are integer bytes. The [automatic example](README.md#run-glm-at-tp4-and-tp8)
uses 144 GiB of capture capacity and 256 MiB batches. Reducing a receiver's
limit in automatic mode can break a later storage election.

## Manual source and target

Use this for a controlled TP4 → TP8 comparison with a known, long-lived
source. Start from the GLM job scripts in the [launch guide](README.md#run-glm-at-tp4-and-tp8).
Keep `MODEL`, `TP`, `NNODES`, `LEADER`, the revision and the SGLang arguments.
Select `manual` in the `srun` command for both jobs. [serve.sh](serve.sh)
sets `MX_CROSSTOP=0` and uses the MX startup wrapper. The full model belongs
on the source. A manual target can use just the matching config, tokenizer
and required model code without any weight files.

Create one unique group ID for the pair and pass the **same value** to both
jobs. Use a new ID after restarting the source. Run this block after setting
the GLM environment and before `srun` in each job. It requires `jq`.

```bash
# Set GROUP once at submission, e.g. export GROUP=$(python -c 'import uuid; print(uuid.uuid4())')
export SOURCE_IP=10.0.0.21  # private IP on the TP4 node, reachable from both TP8 nodes
base=$(jq -cn --arg rev "${MX_CROSSTOP_REVISION:?}" --arg group "${GROUP:?}" \
  '{checkpoint_revision:$rev,group_id:$group,max_manifest_bytes:268435456,max_batch_bytes:268435456}')
case "$TP" in
  4) options=$(jq -c --arg ip "$SOURCE_IP" \
       '. + {role:"source",bind_host:$ip,port:19000,max_staging_bytes:154618822656}' <<<"$base") ;;
  8) options=$(jq -c --arg ip "$SOURCE_IP" \
       '. + {role:"target",source_endpoints:[range(19000;19004) | $ip + ":" + tostring],
             max_staging_bytes:2147483648}' <<<"$base") ;;
  *) exit 2 ;;
esac
export MX_P2P_CROSS_TOPOLOGY="$options"
```

Wait for `CROSS_TOPOLOGY_SOURCE` on all four ranks before starting the
target. Manual listeners use `port + global rank`. Keep ports private.
The first run above uses native installation. To test selective CPU-backed
reads against the same live source, replace the **target** export with

```bash
export MX_P2P_CROSS_TOPOLOGY=$(jq -c \
  '. + {optimized_install:true,prefetch:true,batch_scales:true}' <<<"$options")
```

## Frozen GPU donor

This is a separate experiment with a fresh group ID. The donor **blocks
after publication and never reaches HTTP health**. Do not run a serving
benchmark against it or let a readiness probe restart it. Stop it only after
all readers have finished. Count its GPU-hours when comparing end-to-end cost.

For a compatible GLM NVFP4 TP4 → TP8 test, start with the manual block on
both jobs. Add the following **before launching either job**. Use a single
four-GPU source node, EP1, SGLang 0.5.22 and compatible FlashInfer TRT-LLM
fused layouts. Budget donor HBM for packed dense parameters, scales, split
down projections and any raw GPU mirrors. Use a donor configuration that
leaves enough HBM. Target settings stay identical to the control.

```bash
export MX_P2P_CROSS_TOPOLOGY=$(jq -c \
  '. + {optimized_install:true,optimized_metadata:true,finalized_experts:true,
        packed_down:true,finalized_parameters:true,gpu_only:true}' <<<"$options")
```

Wait for `frozen GPU donor ready` on all TP4 ranks. On the target, confirm
`finalized GPU experts` and `dense GPU tensors`. This snapshot path reads
finalized parameters instead of replaying all raw inputs. Each parameter
must fit within both 1 GiB and the staging limit. A snapshot-only source
may omit `gpu_only` to avoid a second raw mirror. Keep it on the target.

**Kimi MXFP4** needs an SGLang build that registers
`KimiK31ForConditionalGeneration` and compatible FlashInfer kernels. The
reduced fixture used SGLang `0.0.0.dev1+ge79de62d2.d20261104` and FlashInfer
0.7.2 on SM100. For a hybrid trial with doubled TP, use `optimized_install`,
`optimized_metadata`, `finalized_experts` and `packed_down` on both sides.
Add `overlap_reads` and `prefetch` on the target only. Omit `gpu_only` and
`finalized_parameters`. Experts can arrive from GPUs while remaining inputs
come from CPU memory. Size RAM, HBM and manifests for the actual checkpoint.
The full Kimi-K3.1-Pro model still needs qualification.

## Other manual options

All switches below are opt-in. Start with `optimized_install:true`. GPU
examples also use `optimized_metadata:true` on **both** sides for compact
worker metadata. Keep checksums off for GPU-only and snapshot trials.

| Option | Location | Use and constraints |
|---|---|---|
| `gpu_cache_bytes` | Source | Mirror whole raw input arenas up to a per-rank HBM budget. Default zero. Missing arenas come from DRAM. Start without frozen experts. |
| `gpu_cache_target_tp` | Source | Tile cached dense columns for one expected receiver width, 2–64. Requires a GPU cache or `gpu_only`. Zero disables tiling. Incompatible with finalized experts. |
| `gpu_only` | Both for raw inputs | Mirror all required arenas. Missing GPU coverage fails the load. SGLang still processes raw weights. |
| `finalized_experts` | Both | Frozen compatible NVFP4 or MXFP4 experts, one source node, EP1 and target TP twice the donor TP. |
| `packed_down` | Both | Pre-split finalized down projections and scales. Costs extra donor HBM. |
| `finalized_parameters` | Both | Extend a frozen NVFP4 snapshot to remaining parameters. Requires a GPU-only target. |
| `overlap_reads` | Hybrid target | A separate NIXL agent reads finalized experts during CPU-backed installation. Incompatible with GPU-only reads. |
| `node_sharing` | Target | Split replicated windows among local GPUs and gather locally. Requires compact metadata, contiguous full-node groups and identical visible-device lists. Disable checksums, prefetch, GPU-only and overlap. |
| `reduced_prefill_graphs` | Target launcher | Request ten prefill graph sizes. Larger chunks can run eagerly. Decode graphs stay unchanged. Explicit graph settings take precedence. |
| `tuning_snapshot` | Target launcher | Restore a trusted, matching target-TP FlashInfer tuning bundle. No cross-TP kernel or CUDA graph transfer. See [bundle creation and compatibility](../../DEPLOYMENT.md#optional-sglang-target-startup). |

Leave startup tuning off for a loader-only comparison. Test graph changes
separately and remeasure inference latency. Neither launcher option applies
to automatic admission or native installation.
