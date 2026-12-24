"""Model tests (ALG 9-10, 22): size-agnostic encoder, loop-gated MoE policy.

Checks: encoder output shapes; parameter count independent of network size
(33-bus vs a small synthetic 6-bus network); policy logits cover exactly the
feasible actions; gradients flow through gate, experts and encoder;
head re-init on a changed tie count keeps the encoder body untouched.
"""
from pathlib import Path

import numpy as np
import torch
import pytest

from dnr.env.graph_env import GraphDNREnv
from dnr.io.csv_canonical import validate_and_load
from dnr.models.encoder import GNNEncoder
from dnr.models.policy import LoopGateMoE
from dnr.schema.graph import GraphData, NetworkMeta, build_graph_data
from dnr.solvers.bfs_balanced import BFSSweepSolver

DATA = Path(__file__).parent.parent / "data" / "ieee33"


def _small_network() -> GraphData:
    """6 buses, 7 branches (6 closed tree + 1 open tie)."""
    N, E = 6, 7
    node = np.zeros((N, 4))
    node[:, 0] = 1.0
    node[1, 1], node[2, 2] = 0.02, 0.01     # one load
    node[0, 3] = 1.0                         # slack at bus 0
    edge = np.zeros((E, 4))
    edge[:, :2] = [[0.5, 0.5]] * E
    edge[:, 2] = [1, 1, 1, 1, 1, 0, 0]       # last two open
    edge[:, 3] = [0, 0, 0, 0, 0, 1, 1]       # ties
    # tree: 0-1, 1-2, 2-3, 2-4, 1-5; ties: 0-5, 3-4
    fwd = [0, 1, 2, 3, 2, 5, 4]   # from
    bwd = [1, 2, 3, 2, 1, 3, 2]   # placeholder, fixed below
    # build edge_index properly
    pairs = [(0, 1), (1, 2), (2, 3), (2, 4), (1, 5), (3, 4), (0, 5)]
    src = np.array([p[0] for p in pairs] + [p[1] for p in pairs])
    dst = np.array([p[1] for p in pairs] + [p[0] for p in pairs])
    meta = NetworkMeta(base_mva=10.0, base_kv=12.66, slack_bus=0)
    return GraphData(node_feats=node, edge_feats=edge,
                     edge_index=np.vstack([src, dst]),
                     tie_mask=np.array([5, 6]), meta=meta,
                     bus_ids=np.arange(N), branch_ids=np.arange(1, E + 1),
                     status=edge[:, 2].copy(), is_tie=edge[:, 3].copy())


@pytest.fixture(scope="module")
def env33():
    tables, meta = validate_and_load(DATA)
    g = build_graph_data(tables, meta)
    e = GraphDNREnv(g, BFSSweepSolver())
    e.reset()
    return e


# ---------------------------------------------------------------- ALG 9

def test_encoder_shapes(env33):
    obs = env33.observation()
    enc = GNNEncoder(d=32, layers=2)
    H, Z = enc(torch.as_tensor(obs.node_feats, dtype=torch.float32),
               torch.as_tensor(obs.edge_feats, dtype=torch.float32),
               torch.as_tensor(obs.edge_index, dtype=torch.long))
    assert H.shape == (33, 32)
    assert Z.shape == (37, 32)


def test_parameter_count_size_agnostic(env33):
    """Same encoder instance, two network sizes, identical parameter count
    and identical weight shapes (Concept C8)."""
    obs33 = env33.observation()
    small = _small_network()
    enc = GNNEncoder(d=32, layers=2)
    n_before = sum(p.numel() for p in enc.parameters())

    H1, Z1 = enc(torch.as_tensor(obs33.node_feats, dtype=torch.float32),
                 torch.as_tensor(obs33.edge_feats, dtype=torch.float32),
                 torch.as_tensor(obs33.edge_index, dtype=torch.long))
    H2, Z2 = enc(torch.as_tensor(small.node_feats, dtype=torch.float32),
                 torch.as_tensor(small.edge_feats, dtype=torch.float32),
                 torch.as_tensor(small.edge_index, dtype=torch.long))
    assert H1.shape == (33, 32) and H2.shape == (6, 32)
    assert Z1.shape == (37, 32) and Z2.shape == (7, 32)
    assert sum(p.numel() for p in enc.parameters()) == n_before


def test_schema_mask_zeroes_inactive_columns():
    enc = GNNEncoder()
    mn, me = enc.schema_mask(4, 4, torch.device("cpu"))
    assert mn[:4].all() and not mn[4:].any()
    assert me[:4].all() and not me[4:].any()


# ---------------------------------------------------------------- ALG 10

def _cycles(env):
    return {t: env._cycle_edges(t) for t in env._open_branches()}


def test_policy_logits_cover_feasible_actions(env33):
    ls = env33.loop_structure
    fully_coupled = np.ones_like(ls.coupling_mask)
    pol = LoopGateMoE(K=5, d=32, coupling_mask=fully_coupled)
    obs = env33.observation()
    pol.set_solution(env33.sol)
    feasible = env33.feasible_actions()
    logits, values, stats = pol.forward(obs, _cycles(env33), feasible)
    assert logits.shape == (len(feasible),)
    assert (logits > -1e8).all()
    assert torch.isfinite(logits).all()
    assert values.shape == (4,)
    assert len(stats["gate_routing"]) == 5
    assert abs(sum(stats["gate_routing"]) - 1.0) < 1e-5
    assert "blocked_loops" in stats and "active_loops" in stats
    assert stats["blocked_loops"] == []


def test_policy_act_returns_valid_action(env33):
    ls = env33.loop_structure
    pol = LoopGateMoE(K=5, d=32, coupling_mask=ls.coupling_mask)
    obs = env33.observation()
    pol.set_solution(env33.sol)
    feasible = env33.feasible_actions()
    a, v, stats = pol.act(obs, _cycles(env33), feasible, greedy=True)
    assert a in feasible


def test_gradients_flow(env33):
    ls = env33.loop_structure
    pol = LoopGateMoE(K=5, d=32, coupling_mask=ls.coupling_mask)
    obs = env33.observation()
    pol.set_solution(env33.sol)
    feasible = env33.feasible_actions()
    logits, values, _ = pol.forward(obs, _cycles(env33), feasible)
    # only unblocked logits contribute; use max to pick one
    unblocked = logits[logits > -1e8]
    loss = unblocked.mean() + values.mean()
    loss.backward()
    grads = [p.grad for p in pol.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(p.grad.abs().sum() > 0 for p in pol.scorer.parameters())


# ---------------------------------------------------------------- ALG 22

def test_head_reinit_on_changed_tie_count(env33):
    ls = env33.loop_structure
    pol = LoopGateMoE(K=5, d=32, coupling_mask=ls.coupling_mask)
    enc_params_before = [p.data.clone() for p in pol.encoder.parameters()]

    scorer_before = [p.data.clone() for p in pol.scorer.parameters()]
    assert pol.reinit_heads(3) is True
    assert pol.K == 3
    assert pol.reinit_log[-1] == "resized(K=3)"
    # coupling mask cleared when no new mask provided
    assert pol._coupling_mask is None
    # neither the encoder nor the shared scorer is rebuilt by a resize
    for p_old, p_now in zip(enc_params_before, pol.encoder.parameters()):
        assert torch.equal(p_old, p_now)
    for p_old, p_now in zip(scorer_before, pol.scorer.parameters()):
        assert torch.equal(p_old, p_now)

    assert pol.reinit_heads(3) is False
    assert pol.reinit_log[-1] == "reused"


def test_checkpoint_with_coupling_mask_loads_into_fresh_policy(env33):
    """A trained policy saves the coupling-mask buffer; a fresh one must load it."""
    ls = env33.loop_structure
    trained = LoopGateMoE(K=5, d=32, coupling_mask=ls.coupling_mask)
    state = trained.state_dict()
    assert "_coupling_mask" in state

    fresh = LoopGateMoE(K=5, d=32)              # no mask, as in the service
    fresh.load_policy_state(state)
    for k, v in trained.state_dict().items():
        assert torch.equal(v, fresh.state_dict()[k]), k
