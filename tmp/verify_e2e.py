"""End-to-end pipeline verification. Run from the repo root with the venv active."""
import sys, shutil, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

results = []

def check(name, fn):
    try:
        fn()
        results.append(("PASS", name))
        print(f"  PASS  {name}")
    except Exception as e:
        results.append(("FAIL", name, str(e)))
        print(f"  FAIL  {name}: {e}")
        import traceback; traceback.print_exc()

# 1. Catalog + data loading
def test_catalog():
    from dnr.io.registry import get_catalog, reset_catalog
    reset_catalog()
    cat = get_catalog()
    names = cat.names()
    assert "ieee33" in names, f"ieee33 not in catalog: {names}"
    tables, meta = cat.load("ieee33")
    assert len(tables.bus) == 33
    assert meta.slack_bus == 1
    assert meta.v_band == (0.95, 1.05)

# 2. Graph construction
def test_graph():
    from dnr.io.registry import get_catalog, reset_catalog
    from dnr.schema.graph import build_graph_data
    from dnr.schema.loops import find_fundamental_loops
    reset_catalog()
    tables, meta = get_catalog().load("ieee33")
    g = build_graph_data(tables, meta)
    assert g.n_buses == 33
    assert g.n_ties == 5
    loops = find_fundamental_loops(g)
    assert loops.K == 5
    assert loops.coupling_mask.shape == (5, 5)

# 3. BFS solver base case
def test_solver():
    from dnr.io.registry import get_catalog, reset_catalog
    from dnr.schema.graph import build_graph_data
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    reset_catalog()
    tables, meta = get_catalog().load("ieee33")
    g = build_graph_data(tables, meta)
    solver = BFSSweepSolver()
    sol = solver.solve(g)
    assert sol.converged and sol.valid, sol.reason
    assert 200.0 < sol.P_loss_kw < 210.0, f"base loss {sol.P_loss_kw:.2f} kW out of range"
    assert 0.90 < sol.v_min < 0.92, f"v_min {sol.v_min:.4f} unexpected"

# 4. Near-exact reference
def test_reference():
    from dnr.io.registry import get_catalog, reset_catalog
    from dnr.schema.graph import build_graph_data
    from dnr.audit.milp_ref import milp_reference
    reset_catalog()
    tables, meta = get_catalog().load("ieee33")
    g = build_graph_data(tables, meta)
    ref = milp_reference(g)
    assert ref.gap_label != "refused", f"refused: {ref.solver_status}"
    assert ref.P_loss_kw < 160.0, f"ref {ref.P_loss_kw:.2f} kW too high (expected ~139.55)"

# 5. Environment reset + feasible actions
def test_env():
    from dnr.io.registry import get_catalog, reset_catalog
    from dnr.schema.graph import build_graph_data
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    from dnr.env.graph_env import GraphDNREnv, RewardWeights
    reset_catalog()
    tables, meta = get_catalog().load("ieee33")
    g = build_graph_data(tables, meta)
    solver = BFSSweepSolver()
    env = GraphDNREnv(g, solver, weights=RewardWeights(), max_steps=10, patience=3)
    env.reset()
    assert env.baseline.P_loss_kw > 0
    feasible = env.feasible_actions()
    assert len(feasible) > 0, "no feasible actions after reset"

# 6. Environment step + reward component sum
def test_env_step():
    from dnr.io.registry import get_catalog, reset_catalog
    from dnr.schema.graph import build_graph_data
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    from dnr.env.graph_env import GraphDNREnv, RewardWeights
    reset_catalog()
    tables, meta = get_catalog().load("ieee33")
    g = build_graph_data(tables, meta)
    solver = BFSSweepSolver()
    env = GraphDNREnv(g, solver, weights=RewardWeights(), max_steps=10, patience=3)
    env.reset()
    feasible = env.feasible_actions()
    # evaluate should not raise (checks reward component sum internally)
    for a in feasible[:3]:
        res = env.evaluate(a)
        if res["valid"]:
            comp_sum = sum(res["reward_components"].values())
            assert abs(comp_sum - res["reward"]) < 1e-9, \
                f"components {comp_sum} != reward {res['reward']}"
            break

# 7. Policy forward pass
def test_policy():
    from dnr.io.registry import get_catalog, reset_catalog
    from dnr.schema.graph import build_graph_data
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    from dnr.env.graph_env import GraphDNREnv, RewardWeights
    from dnr.models.policy import LoopGateMoE
    reset_catalog()
    tables, meta = get_catalog().load("ieee33")
    g = build_graph_data(tables, meta)
    solver = BFSSweepSolver()
    env = GraphDNREnv(g, solver, weights=RewardWeights(), max_steps=10, patience=3)
    obs = env.reset()
    policy = LoopGateMoE(K=g.n_ties, d=16, layers=1)
    cycles = {t: env._cycle_edges(t) for t in env._open_branches()}
    feasible = env.feasible_actions()
    logits, values, stats = policy.forward(obs, cycles, feasible)
    assert logits.shape[0] == len(feasible)
    assert values.shape[0] == 4   # 4 objectives

# 8. Full job run end-to-end (no checkpoint)
def test_job():
    from dnr.service.jobs import JobSpec, run_job, _jobs
    tmp = Path(tempfile.mkdtemp(prefix="dnr_e2e_"))
    try:
        shutil.copy(ROOT / "data/ieee33/bus.csv",    tmp / "bus.csv")
        shutil.copy(ROOT / "data/ieee33/branch.csv", tmp / "branch.csv")
        shutil.copy(ROOT / "data/ieee33/config.csv", tmp / "config.csv")
        spec = JobSpec(upload_path=str(tmp), job_id="e2e_test",
                       mode="zero_shot", checkpoint="", budget=30, seed=0)
        report = run_job(spec)
        d = report.as_dict()
        assert d["before"]["P_loss_kw"] > 0
        assert d["after"]["P_loss_kw"] > 0
        assert d["before"]["P_loss_kw"] >= d["after"]["P_loss_kw"] or d["no_op"], \
            f"Loss increased without no-op: before={d['before']['P_loss_kw']:.2f} after={d['after']['P_loss_kw']:.2f}"
        assert d["gap_label"] in ("near-exact", "heuristic", "refused", "none"), \
            f"Unexpected gap_label: {d['gap_label']}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

# 9. Profiles module
def test_profiles():
    from dnr.io.profiles import FlatProfile, SinusoidalProfile, StepProfile, random_scale
    import numpy as np
    rng = np.random.default_rng(42)
    assert FlatProfile(1.2).at(0) == 1.2
    sp = SinusoidalProfile()
    assert 0.7 < sp.at(18) < 1.4
    stp = StepProfile([(0, 0.5), (8, 1.0), (18, 1.3)])
    assert stp.at(0) == 0.5
    assert stp.at(10) == 1.0
    assert stp.at(20) == 1.3
    s = random_scale(rng, 0.8, 1.2)
    assert 0.8 <= s <= 1.2

# 10. Registry format detection
def test_registry():
    from dnr.io.registry import get_catalog, reset_catalog, detect_format
    reset_catalog()
    cat = get_catalog()
    for name in cat.names():
        entry = cat.entry(name)
        p = entry.resolved_path()
        assert p.exists(), f"catalog path missing: {p}"

# Run all checks
print("=" * 60)
print("DNR End-to-End Verification")
print("=" * 60)
for name, fn in [
    ("1. Catalog + data loading",  test_catalog),
    ("2. Graph construction",       test_graph),
    ("3. BFS solver base case",     test_solver),
    ("4. Near-exact reference",     test_reference),
    ("5. Environment reset",        test_env),
    ("6. Env step + reward check",  test_env_step),
    ("7. Policy forward pass",      test_policy),
    ("8. Full job run",             test_job),
    ("9. Profiles module",          test_profiles),
    ("10. Registry format detect",  test_registry),
]:
    check(name, fn)

print()
passed = sum(1 for r in results if r[0] == "PASS")
failed = sum(1 for r in results if r[0] == "FAIL")
print(f"Results: {passed} passed, {failed} failed")

# Write results to file
out = Path(__file__).parent / "e2e_results.txt"
lines = []
for r in results:
    if r[0] == "PASS":
        lines.append(f"PASS  {r[1]}")
    else:
        lines.append(f"FAIL  {r[1]}: {r[2]}")
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Results written to {out}")

if failed > 0:
    sys.exit(1)
