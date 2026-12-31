# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for topology-aware source selection: the topology provider, the
``TopologyAwareSelector`` scoring, and a datacenter-topology simulation that
asserts the locality headline (drives the real selector, no GPU hardware)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from modelexpress import p2p_pb2
from modelexpress.source_selection import (
    UNKNOWN_LOAD_PRIOR,
    RendezvousHashSelector,
    TopologyAwareSelector,
    get_selector,
)
from modelexpress.topology import (
    TopologyPolicy,
    apply_policy,
    blocks_selection,
    count_in_domain,
    warn_if_no_domain_match,
    local_topology,
    resolve_levels,
    resolve_policy,
    wait_for_domain,
)

LEVELS = "region,zone,block,rack,host"  # Grove ClusterTopology domains


def _ctx(worker_id="target-0", worker_rank=0, model_name="m"):
    return SimpleNamespace(
        worker_id=worker_id,
        worker_rank=worker_rank,
        identity=SimpleNamespace(model_name=model_name),
    )


def _ref(mx_source_id, topology=None, worker_rank=0):
    return p2p_pb2.SourceInstanceRef(
        mx_source_id=mx_source_id,
        worker_id=f"w-{mx_source_id}",
        model_name="m",
        worker_rank=worker_rank,
        topology=topology or {},
    )


def _set_topology(monkeypatch, levels, local):
    monkeypatch.setenv("MX_P2P_TOPOLOGY_LEVELS", levels)
    monkeypatch.setenv("MX_P2P_TOPOLOGY", local)


@pytest.fixture(autouse=True)
def _no_dynamo_topology_dir(monkeypatch, tmp_path):
    # Neutralize the Dynamo topology-dir fallback so tests are hermetic; a test
    # that wants it points DYN_TOPOLOGY_MOUNT_PATH at a dir it populates.
    monkeypatch.setenv("DYN_TOPOLOGY_MOUNT_PATH", str(tmp_path / "absent"))
    monkeypatch.setattr("modelexpress.topology._expired_waits", set())


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


def test_resolve_levels_parses_and_trims():
    assert resolve_levels(" region , zone,rack ") == ["region", "zone", "rack"]


def test_resolve_levels_defaults_to_grove_order_when_unset(monkeypatch):
    from modelexpress.topology import GROVE_TOPOLOGY_DOMAINS

    monkeypatch.delenv("MX_P2P_TOPOLOGY_LEVELS", raising=False)
    assert resolve_levels() == list(GROVE_TOPOLOGY_DOMAINS)
    assert resolve_levels("") == list(GROVE_TOPOLOGY_DOMAINS)


def test_reads_dynamo_topology_dir(monkeypatch, tmp_path):
    # No MX_P2P_TOPOLOGY -> read the Dynamo operator's projected dir (one file
    # per domain, contents = value), the same source Dynamo's KV transfer reads.
    d = tmp_path / "topo"
    d.mkdir()
    (d / "block").write_text("b1\n")
    (d / "rack").write_text("r3")
    (d / "host").write_text("node7\n")
    (d / ".hidden").write_text("ignore")
    monkeypatch.setenv("DYN_TOPOLOGY_MOUNT_PATH", str(d))
    monkeypatch.delenv("MX_P2P_TOPOLOGY", raising=False)
    assert local_topology() == {"block": "b1", "rack": "r3", "host": "node7"}


def test_grove_domains_match_cluster_topology_enum():
    from modelexpress.topology import GROVE_TOPOLOGY_DOMAINS

    # Must match Grove ClusterTopology (clustertopologies.grove.io) spec.levels
    # domain enum exactly, or this node's map misaligns with the fleet.
    assert set(GROVE_TOPOLOGY_DOMAINS) == {
        "region",
        "zone",
        "datacenter",
        "block",
        "rack",
        "host",
        "numa",
    }


def test_resolve_levels_warns_on_non_grove_domain(caplog):
    import logging

    from modelexpress import topology as topo

    topo._warned_unknown.clear()
    with caplog.at_level(logging.WARNING, logger="modelexpress.topology"):
        levels = topo.resolve_levels("rack,rail")  # "rail" is not a Grove domain
    assert levels == ["rack", "rail"]  # non-Grove domain still used, not dropped
    assert any("rail" in rec.getMessage() for rec in caplog.records)


def test_local_topology_parses_json():
    assert local_topology('{"rack": "r3", "rail": "leaf2"}') == {
        "rack": "r3",
        "rail": "leaf2",
    }


def test_local_topology_bad_json_is_empty():
    assert local_topology("{not json") == {}


def test_local_topology_non_object_is_empty():
    assert local_topology('["r3"]') == {}


def test_local_topology_unset_is_empty():
    assert local_topology("") == {}


# ---------------------------------------------------------------------------
# Selector ordering
# ---------------------------------------------------------------------------


def test_prefers_narrowest_shared_domain(monkeypatch):
    _set_topology(
        monkeypatch, LEVELS, '{"region":"us","zone":"z1","block":"b1","rack":"r3"}'
    )
    cands = [
        _ref("far", {"region": "us", "zone": "z2", "block": "b9", "rack": "r9"}),
        _ref("block", {"region": "us", "zone": "z1", "block": "b1", "rack": "r9"}),
        _ref("rack", {"region": "us", "zone": "z1", "block": "b1", "rack": "r3"}),
        _ref("none", {"region": "eu"}),
    ]
    order = [c.mx_source_id for c in TopologyAwareSelector().order(cands, _ctx())]
    assert order[0] == "rack"  # deepest shared domain wins
    assert order[1] == "block"
    assert order[-1] == "none"  # shares nothing -> last


def test_collapses_to_rendezvous_without_levels(monkeypatch):
    # No levels configured -> every shared_depth is -1 -> pure rendezvous jitter.
    monkeypatch.delenv("MX_P2P_TOPOLOGY_LEVELS", raising=False)
    monkeypatch.delenv("MX_P2P_TOPOLOGY", raising=False)
    ctx = _ctx()
    cands = [_ref(f"src{i:04x}", {"rack": f"r{i}"}) for i in range(6)]
    topo_order = [c.mx_source_id for c in TopologyAwareSelector().order(cands, ctx)]
    rdv_order = [c.mx_source_id for c in RendezvousHashSelector().order(cands, ctx)]
    assert topo_order == rdv_order


def test_missing_topology_field_treated_as_no_share(monkeypatch):
    # A candidate object with no topology attribute (old server) must not raise.
    _set_topology(monkeypatch, LEVELS, '{"rack":"r3"}')
    ctx = _ctx()
    bare = [
        SimpleNamespace(mx_source_id=f"s{i}", worker_id=f"w{i}", worker_rank=0)
        for i in range(4)
    ]
    ordered = TopologyAwareSelector().order(bare, ctx)
    assert {c.mx_source_id for c in ordered} == {f"s{i}" for i in range(4)}


def test_within_tier_spreads_deterministically(monkeypatch):
    # Sources all in the same rack (equidistant): topology gives no signal, so
    # the jitter tiebreak decides -- deterministic and identical to rendezvous.
    _set_topology(monkeypatch, LEVELS, '{"region":"us","rack":"r3"}')
    ctx = _ctx()
    same = [_ref(f"src{i:04x}", {"region": "us", "rack": "r3"}) for i in range(8)]
    a = [c.mx_source_id for c in TopologyAwareSelector().order(same, ctx)]
    b = [c.mx_source_id for c in TopologyAwareSelector().order(same, ctx)]
    assert a == b  # deterministic
    assert len(set(a)) == len(a)  # a total order, no dupes


def test_registered_and_resolvable(monkeypatch):
    monkeypatch.setenv("MX_P2P_SOURCE_SELECTOR", "topology_aware")
    from modelexpress.source_selection import get_configured_selector

    assert get_configured_selector().name == "topology_aware"


# ---------------------------------------------------------------------------
# Composition with load-aware (opt-in within-tier blend)
#
# These use real SourceInstanceRef messages carrying BOTH topology and
# source_load, because source_load is optional on the wire and the blend reads
# its presence: None leaves the field unset.
# ---------------------------------------------------------------------------


def _blend_ref(sid, topology, source_load):
    ref = p2p_pb2.SourceInstanceRef(
        mx_source_id=sid,
        worker_id=f"w-{sid}",
        worker_rank=0,
        topology=topology,
    )
    if source_load is not None:
        ref.source_load = source_load
    return ref


def test_load_blend_off_by_default_is_pure_topology(monkeypatch):
    _set_topology(monkeypatch, LEVELS, '{"rack":"r3"}')
    monkeypatch.delenv("MX_P2P_TOPOLOGY_LOAD_WEIGHT", raising=False)
    ctx = _ctx()
    sel = TopologyAwareSelector()
    assert sel.w_load == 0.0
    # Same rack (equal depth); with weight 0 the order is pure jitter, so the
    # busy source is NOT demoted relative to the load-free ordering.
    loaded = [_blend_ref("a", {"rack": "r3"}, 0.9), _blend_ref("b", {"rack": "r3"}, 0.0)]
    flat = [_blend_ref("a", {"rack": "r3"}, 0.0), _blend_ref("b", {"rack": "r3"}, 0.0)]
    assert [c.mx_source_id for c in sel.order(loaded, ctx)] == [
        c.mx_source_id for c in sel.order(flat, ctx)
    ]


def test_load_blend_steers_within_tier(monkeypatch):
    _set_topology(monkeypatch, LEVELS, '{"rack":"r3"}')
    monkeypatch.setenv("MX_P2P_TOPOLOGY_LOAD_WEIGHT", "1.0")
    ctx = _ctx()
    # Same tier (rack): the heavily loaded source is pushed behind the idle one.
    cands = [_blend_ref("busy", {"rack": "r3"}, 0.95), _blend_ref("idle", {"rack": "r3"}, 0.0)]
    order = [c.mx_source_id for c in TopologyAwareSelector().order(cands, ctx)]
    assert order[0] == "idle"


def test_load_blend_never_overrides_locality(monkeypatch):
    # A closer-but-busy source still beats a far-but-idle one: locality is the
    # primary key, load only breaks ties within a tier.
    _set_topology(monkeypatch, LEVELS, '{"region":"us","rack":"r3"}')
    monkeypatch.setenv("MX_P2P_TOPOLOGY_LOAD_WEIGHT", "1.0")
    ctx = _ctx()
    cands = [
        _blend_ref("near", {"region": "us", "rack": "r3"}, 0.99),
        _blend_ref("far", {"region": "us", "rack": "r9"}, 0.0),
    ]
    order = [c.mx_source_id for c in TopologyAwareSelector().order(cands, ctx)]
    assert order[0] == "near"


def test_load_blend_unset_source_load_is_unknown_not_idle(monkeypatch):
    # An unset optional float reads as 0.0. Scoring that as idle would put
    # sources that published no reading ahead of same-tier sources reporting
    # real load; like load_aware, unknown must take the neutral prior.
    _set_topology(monkeypatch, LEVELS, '{"rack":"r3"}')
    monkeypatch.setenv("MX_P2P_TOPOLOGY_LOAD_WEIGHT", "1.0")
    ctx = _ctx()
    sel = TopologyAwareSelector()
    # Same identity, so only the load term differs between the three.
    unknown = _blend_ref("s", {"rack": "r3"}, None)
    idle = _blend_ref("s", {"rack": "r3"}, 0.0)
    light = _blend_ref("s", {"rack": "r3"}, 0.3)
    assert not unknown.HasField("source_load")
    depth, unknown_tiebreak = sel.score(unknown, ctx)
    idle_depth, idle_tiebreak = sel.score(idle, ctx)
    assert depth == idle_depth
    assert idle_tiebreak - unknown_tiebreak == pytest.approx(UNKNOWN_LOAD_PRIOR)
    assert sel.score(light, ctx) > sel.score(unknown, ctx)



def test_load_blend_orders_unset_source_load_like_load_aware(monkeypatch):
    # Same rack, one source with no reading and one at 0.3. Within a tier the
    # blend should rank them the way load_aware does, so both selectors put the
    # unknown source first for the same share of targets.
    _set_topology(monkeypatch, LEVELS, '{"rack":"r3"}')
    monkeypatch.delenv("MX_P2P_TOPOLOGY_LOAD_WEIGHT", raising=False)
    monkeypatch.setenv("MX_P2P_LOAD_WEIGHT", "1.0")
    cands = [_blend_ref("unknown", {"rack": "r3"}, None), _blend_ref("light", {"rack": "r3"}, 0.3)]
    topology = TopologyAwareSelector()
    load_aware = get_selector("load_aware")
    targets = [_ctx(worker_id=f"target-{i}") for i in range(2000)]

    def unknown_first(sel):
        return sum(sel.order(cands, ctx)[0].mx_source_id == "unknown" for ctx in targets)

    assert unknown_first(topology) == unknown_first(load_aware)

def test_negative_load_weight_clamped(monkeypatch):
    monkeypatch.setenv("MX_P2P_TOPOLOGY_LOAD_WEIGHT", "-2.0")
    assert TopologyAwareSelector().w_load == 0.0


def test_non_finite_load_weight_rejected(monkeypatch):
    # inf/nan would poison score() (inf * 0.0 -> nan) and break ordering; envs
    # rejects non-finite floats, so the weight falls back to 0.0.
    for bad in ("inf", "-inf", "nan"):
        monkeypatch.setenv("MX_P2P_TOPOLOGY_LOAD_WEIGHT", bad)
        assert TopologyAwareSelector().w_load == 0.0


def test_load_weight_falls_back_to_load_aware_env(monkeypatch):
    # One knob: when MX_P2P_TOPOLOGY_LOAD_WEIGHT is unset but the load_aware
    # weight is present (both features deployed), topology_aware uses it; an
    # explicit topology weight still overrides the shared knob.
    from modelexpress import envs as envs_mod

    monkeypatch.delenv("MX_P2P_TOPOLOGY_LOAD_WEIGHT", raising=False)
    # The fallback keys on the operator having SET the shared knob, not on the
    # load_aware feature's compiled-in 1.0 default, so it must be the env var.
    monkeypatch.setenv("MX_P2P_LOAD_WEIGHT", "0.8")
    monkeypatch.setattr(envs_mod, "MX_P2P_LOAD_WEIGHT", 0.8, raising=False)
    assert TopologyAwareSelector().w_load == 0.8
    monkeypatch.setenv("MX_P2P_TOPOLOGY_LOAD_WEIGHT", "0.0")
    assert TopologyAwareSelector().w_load == 0.0


# ---------------------------------------------------------------------------
# Datacenter-topology simulation (drives the real selector; no GPU hardware)
# ---------------------------------------------------------------------------


def _fleet(blocks, racks_per_block, hosts_per_rack):
    """Synthesize sources across a region/block/rack/host Grove hierarchy."""
    sources = []
    for b in range(blocks):
        for r in range(racks_per_block):
            for h in range(hosts_per_rack):
                sid = f"b{b}-r{r}-h{h}"
                sources.append(
                    _ref(
                        sid,
                        {
                            "region": "us",
                            "block": f"block{b}",
                            "rack": f"block{b}-rack{r}",
                            "host": sid,
                        },
                    )
                )
    return sources


def test_simulation_topology_localizes_vs_rendezvous(monkeypatch):
    """Multi-block/rack sim: topology_aware pulls from same-rack sources far more
    often than rendezvous_hash, and never worse on within-rack balance. This is
    the headline the design doc calls out (packed single-rack collapses to
    rendezvous; a topology-diverse spread is where the policy pays off)."""
    monkeypatch.setenv("MX_P2P_TOPOLOGY_LEVELS", LEVELS)
    sources = _fleet(blocks=4, racks_per_block=2, hosts_per_rack=4)  # 32 sources

    topo_same_rack = 0
    rdv_same_rack = 0
    # rack_id -> {source_id -> pick count}, to check balance *within* each rack.
    picks_by_rack: dict[str, dict[str, int]] = {}
    n_targets = 200
    for t in range(n_targets):
        # each target sits on some block/rack
        my_block = t % 4
        my_rack = (t // 4) % 2
        my_rack_id = f"block{my_block}-rack{my_rack}"
        monkeypatch.setenv(
            "MX_P2P_TOPOLOGY",
            f'{{"region":"us","block":"block{my_block}",'
            f'"rack":"{my_rack_id}","host":"target-{t}"}}',
        )
        ctx = _ctx(worker_id=f"target-{t}", worker_rank=t)
        topo_pick = get_selector("topology_aware").order(sources, ctx)[0]
        rdv_pick = get_selector("rendezvous_hash").order(sources, ctx)[0]
        if topo_pick.topology.get("rack") == my_rack_id:
            topo_same_rack += 1
        if rdv_pick.topology.get("rack") == my_rack_id:
            rdv_same_rack += 1
        rack = picks_by_rack.setdefault(my_rack_id, {})
        rack[topo_pick.mx_source_id] = rack.get(topo_pick.mx_source_id, 0) + 1

    # Headline: topology_aware keeps the pull local (same rack) far more often.
    assert topo_same_rack == n_targets  # every target's first choice is in-rack
    assert rdv_same_rack < n_targets  # rendezvous is topology-blind
    # Guardrail: within EACH rack the jitter tiebreak still spreads picks across
    # that rack's hosts -- no single source absorbs its whole rack. Every rack
    # (8 racks x ~25 targets each over 4 hosts) must use >= 2 distinct hosts, and
    # no host may take more than 60% of its rack's targets.
    assert len(picks_by_rack) == 8  # all racks served
    for rack_id, per_source in picks_by_rack.items():
        total = sum(per_source.values())
        assert len(per_source) >= 2, (rack_id, per_source)
        assert max(per_source.values()) <= 0.6 * total, (rack_id, per_source)


def test_shared_depth_is_a_hierarchical_prefix_not_deepest_match(monkeypatch):
    """A rack label reused under a different block is not rack-adjacent.

    Domain values are only unique within their parent level, so matching must
    stop at the first level that disagrees. Otherwise a source in another block
    that happens to reuse this rack's label outranks a source that shares the
    block, and locality ordering inverts.
    """
    _set_topology(monkeypatch, "block,rack", '{"block":"b1","rack":"r3"}')
    sel = TopologyAwareSelector()
    same_block_other_rack = {"block": "b1", "rack": "r1"}
    other_block_same_rack_label = {"block": "b2", "rack": "r3"}
    truly_same_rack = {"block": "b1", "rack": "r3"}
    assert sel._shared_depth(same_block_other_rack) == 0
    assert sel._shared_depth(other_block_same_rack_label) == -1
    assert sel._shared_depth(truly_same_rack) == 1
    # Ordering must agree: same block beats a colliding rack label.
    assert sel._shared_depth(same_block_other_rack) > sel._shared_depth(
        other_block_same_rack_label
    )


# ---------------------------------------------------------------------------
# Transfer-domain policy
# ---------------------------------------------------------------------------


def _zone_ref(mx_source_id, zone=None):
    return _ref(mx_source_id, topology={"zone": zone} if zone else None)


def _policy(enforcement="required", local_value="az1"):
    return TopologyPolicy(domain="zone", enforcement=enforcement, local_value=local_value)


def test_resolve_policy_none_when_domain_unset(monkeypatch):
    monkeypatch.delenv("MX_P2P_TOPOLOGY_DOMAIN", raising=False)
    assert resolve_policy(timeout=0) is None


def test_resolve_policy_defaults_to_required(monkeypatch):
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "zone")
    monkeypatch.delenv("MX_P2P_TOPOLOGY_ENFORCEMENT", raising=False)
    monkeypatch.setenv("MX_P2P_TOPOLOGY", '{"zone": "az1"}')
    assert resolve_policy(timeout=0) == _policy()


def test_resolve_policy_invalid_enforcement_fails_closed(monkeypatch, caplog):
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "zone")
    monkeypatch.setenv("MX_P2P_TOPOLOGY_ENFORCEMENT", "prefered")
    monkeypatch.setenv("MX_P2P_TOPOLOGY", '{"zone": "az1"}')
    assert resolve_policy(timeout=0).required
    assert "prefered" in caplog.text


def test_resolve_policy_reads_dynamo_dir(monkeypatch, tmp_path):
    d = tmp_path / "topo"
    d.mkdir()
    (d / "zone").write_text("use1-az4\n")
    monkeypatch.setenv("DYN_TOPOLOGY_MOUNT_PATH", str(d))
    monkeypatch.delenv("MX_P2P_TOPOLOGY", raising=False)
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "zone")
    monkeypatch.setenv("MX_P2P_TOPOLOGY_ENFORCEMENT", "preferred")
    assert resolve_policy(timeout=0) == _policy("preferred", "use1-az4")


def test_resolve_policy_unknown_local_value(monkeypatch):
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "zone")
    monkeypatch.setenv("MX_P2P_TOPOLOGY", '{"rack": "r1"}')
    assert resolve_policy(timeout=0).local_value is None


@pytest.mark.parametrize("value", ["", " \t\n", None, [], {}, 42, True])
def test_required_policy_rejects_invalid_domain_values(monkeypatch, value):
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "site")
    monkeypatch.setenv("MX_P2P_TOPOLOGY_ENFORCEMENT", "required")
    monkeypatch.setenv("MX_P2P_TOPOLOGY", json.dumps({"site": value}))

    policy = resolve_policy(timeout=0)

    assert policy.local_value is None
    assert blocks_selection(policy)


@pytest.mark.parametrize("value", ["", " \t\n"])
def test_required_policy_rejects_empty_values_even_when_equal(value):
    policy = TopologyPolicy("site", "required", value)
    assert blocks_selection(policy)
    assert apply_policy([SimpleNamespace(topology={"site": value})], policy) == []


def test_local_topology_does_not_coerce_domain_values():
    assert local_topology('{"site": 42, "rack": "rack-a"}') == {"rack": "rack-a"}


def test_resolve_policy_preferred_does_not_wait(monkeypatch):
    # preferred with an unknown value only keeps the selector's order.
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "zone")
    monkeypatch.setenv("MX_P2P_TOPOLOGY_ENFORCEMENT", "preferred")
    monkeypatch.delenv("MX_P2P_TOPOLOGY", raising=False)
    sleeps = []
    monkeypatch.setattr("modelexpress.topology.time.sleep", sleeps.append)
    assert resolve_policy(timeout=30.0).local_value is None
    assert sleeps == []


def test_resolve_policy_logs_actual_wait(monkeypatch, caplog):
    # After the first expiry later calls wait 0s; the log must not claim 30s.
    monkeypatch.setenv("MX_P2P_TOPOLOGY_DOMAIN", "zone")
    monkeypatch.delenv("MX_P2P_TOPOLOGY_ENFORCEMENT", raising=False)
    monkeypatch.delenv("MX_P2P_TOPOLOGY", raising=False)
    clock = [0.0]
    monkeypatch.setattr("modelexpress.topology.time.monotonic", lambda: clock[0])

    def fake_sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr("modelexpress.topology.time.sleep", fake_sleep)
    with caplog.at_level("WARNING", logger="modelexpress.topology"):
        resolve_policy(timeout=30.0)
        resolve_policy(timeout=30.0)
    waits = [r.getMessage() for r in caplog.records if "reports no value" in r.getMessage()]
    assert "waited 30.0s" in waits[0]
    assert "waited 0.0s" in waits[1]


def test_wait_for_domain_polls_until_file_appears(monkeypatch, tmp_path):
    # The operator patches the pod label after scheduling, so the Downward API
    # file shows up only after startup has begun.
    d = tmp_path / "topo"
    d.mkdir()
    monkeypatch.setenv("DYN_TOPOLOGY_MOUNT_PATH", str(d))
    monkeypatch.delenv("MX_P2P_TOPOLOGY", raising=False)
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        (d / "zone").write_text("az1")

    monkeypatch.setattr("modelexpress.topology.time.sleep", fake_sleep)
    assert wait_for_domain("zone", timeout=30.0)["zone"] == "az1"
    assert len(sleeps) == 1


def test_wait_for_domain_waits_once_per_process(monkeypatch, tmp_path):
    # Load and publish both resolve the domain; a missing file must not cost the
    # timeout twice, but a file that appears after the first wait still counts.
    d = tmp_path / "topo"
    d.mkdir()
    monkeypatch.setenv("DYN_TOPOLOGY_MOUNT_PATH", str(d))
    monkeypatch.delenv("MX_P2P_TOPOLOGY", raising=False)
    clock = [0.0]
    monkeypatch.setattr("modelexpress.topology.time.monotonic", lambda: clock[0])
    sleeps = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr("modelexpress.topology.time.sleep", fake_sleep)
    assert "zone" not in wait_for_domain("zone", timeout=3.0)
    assert sum(sleeps) == 3.0

    sleeps.clear()
    assert "zone" not in wait_for_domain("zone", timeout=3.0)
    assert sleeps == []

    (d / "zone").write_text("az1")
    assert wait_for_domain("zone", timeout=3.0)["zone"] == "az1"
    assert sleeps == []


def test_apply_policy_none_is_identity():
    refs = [_zone_ref("a", "az2"), _zone_ref("b", "az1")]
    assert apply_policy(refs, None) == refs


def test_apply_policy_required_drops_other_and_unknown_domains():
    refs = [_zone_ref("a", "az2"), _zone_ref("b"), _zone_ref("c", "az1"), _zone_ref("d", "az1")]
    assert [r.mx_source_id for r in apply_policy(refs, _policy())] == ["c", "d"]


def test_apply_policy_required_with_unknown_local_drops_all():
    refs = [_zone_ref("a", "az1"), _zone_ref("b")]
    assert apply_policy(refs, _policy(local_value=None)) == []


def test_blocks_selection_only_for_required_with_unknown_local():
    assert not blocks_selection(None)
    assert not blocks_selection(_policy())
    assert not blocks_selection(_policy("preferred", local_value=None))
    assert blocks_selection(_policy(local_value=None))


def test_count_in_domain():
    refs = [_zone_ref("a", "az2"), _zone_ref("b", "az1"), _zone_ref("c"), _zone_ref("d", "az1")]
    assert count_in_domain(refs, _policy("preferred")) == 2
    assert count_in_domain(refs, _policy(local_value=None)) == 0


def test_warn_if_no_domain_match(caplog):
    refs = [_zone_ref("a", "az2"), _zone_ref("b"), _zone_ref("blank", " \t\n")]
    with caplog.at_level("WARNING", logger="modelexpress.topology"):
        warn_if_no_domain_match(refs, _policy("preferred"), 0)
        warn_if_no_domain_match([], _policy(), 0)
        warn_if_no_domain_match(refs + [_zone_ref("c", "az1")], _policy(), 0)
        assert caplog.records == []
        warn_if_no_domain_match(refs, _policy(), 0)
    assert "2 without published 'zone'" in caplog.text
    assert "1 in another zone" in caplog.text


def test_apply_policy_preferred_is_a_stable_partition():
    refs = [_zone_ref("a", "az2"), _zone_ref("b", "az1"), _zone_ref("c"), _zone_ref("d", "az1")]
    out = apply_policy(refs, _policy("preferred"))
    assert [r.mx_source_id for r in out] == ["b", "d", "a", "c"]
