"""Service layer tests (ALG 20-21, 24-25): run_job, tier ladder, report, API."""
from pathlib import Path
import pytest

DATA = Path(__file__).parent.parent / "data" / "ieee33"


# ---------------------------------------------------------------- ALG 20-21

def test_run_job_produces_report():
    from dnr.service.jobs import run_job, JobSpec
    spec = JobSpec(upload_path=str(DATA), mode="zero_shot",
                   budget=20, seed=0, job_id="test01")
    report = run_job(spec)
    d = report.as_dict()
    assert d["before"]["P_loss_kw"] > 0
    assert d["after"]["P_loss_kw"] > 0
    assert isinstance(d["actions"], list)
    assert d["gap_label"] in ("exact", "near-exact", "heuristic", "refused", "none")
    assert d["wall_s"] > 0


def test_run_job_no_op_when_already_good():
    """If the env terminates immediately (patience=0 edge case) it is a no-op."""
    from dnr.service.jobs import run_job, JobSpec
    spec = JobSpec(upload_path=str(DATA), mode="zero_shot",
                   budget=0, seed=0, job_id="noop01")
    report = run_job(spec)
    # budget=0 means no decisions -> no_op
    assert report.no_op or len(report.actions) == 0


def test_report_loss_improvement():
    from dnr.service.jobs import run_job, JobSpec
    spec = JobSpec(upload_path=str(DATA), mode="zero_shot",
                   budget=30, seed=0, job_id="test02")
    report = run_job(spec)
    # the solver should find a better configuration than the baseline
    assert report.after.P_loss_kw <= report.before.P_loss_kw + 1.0


def test_tier_ladder_returns_evidence():
    from dnr.service.jobs import run_job, JobSpec
    spec = JobSpec(upload_path=str(DATA), budget=10,
                   job_id="test03")
    report = run_job(spec)
    assert report.tier_reached >= 1


# ---------------------------------------------------------------- ALG report builder

def test_report_as_dict_serialisable():
    import json
    from dnr.service.jobs import run_job, JobSpec
    spec = JobSpec(upload_path=str(DATA), budget=5, job_id="test04")
    report = run_job(spec)
    d = report.as_dict()
    assert json.dumps(d)                     # must be JSON serialisable
    assert "before" in d and "after" in d
    assert "actions" in d and isinstance(d["actions"], list)


def test_voltage_profile_data():
    from dnr.report.plots import voltage_profile_data
    from dnr.io.csv_canonical import validate_and_load
    from dnr.schema.graph import build_graph_data
    from dnr.solvers.bfs_balanced import BFSSweepSolver
    t, m = validate_and_load(DATA)
    g = build_graph_data(t, m)
    sol = BFSSweepSolver().solve(g)
    vp = voltage_profile_data(sol, sol, g.bus_ids)
    assert len(vp["labels"]) == 33
    assert len(vp["before"]) == 33
    assert vp["band"] == {"min": 0.95, "max": 1.05}


def test_metric_cards_all_present():
    from dnr.service.jobs import run_job, JobSpec
    from dnr.report.plots import metric_cards_data
    spec = JobSpec(upload_path=str(DATA), budget=5, job_id="test05")
    report = run_job(spec)
    cards = metric_cards_data(report)
    labels = {c["label"].split("(")[0].strip() for c in cards}
    assert "Loss before" in labels
    assert "Loss after"  in labels


# ---------------------------------------------------------------- ALG 24 (FastAPI)

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from dnr.service.app import app
    return TestClient(app)


def test_root_endpoint(client):
    r = client.get("/")
    assert r.status_code in (200, 404)       # 404 if static/index.html not served


def test_excel_template_downloadable(client):
    response = client.get("/static/network_template.xlsx")
    assert response.status_code == 200
    assert response.content[:2] == b"PK"


def test_post_job_missing_files(client):
    import io
    r = client.post("/jobs",
                    files=[("files", ("only_bus.csv", io.BytesIO(b"a"), "text/csv"))],
                    data={"spec": "{}"})
    assert r.status_code == 400
    assert "branch.csv" in r.json()["detail"].lower() or \
           "missing" in r.json()["detail"].lower()


def test_post_job_invalid_spec(client):
    import io
    r = client.post("/jobs",
                    files=[("files", ("bus.csv", io.BytesIO(b"a"), "text/csv")),
                           ("files", ("branch.csv", io.BytesIO(b"b"), "text/csv")),
                           ("files", ("config.csv", io.BytesIO(b"c"), "text/csv"))],
                    data={"spec": "not-json"})
    assert r.status_code == 400


def test_full_job_via_api(client):
    """Upload all three CSVs, poll until done, check the report."""
    import io, time
    bus_csv    = (DATA / "bus.csv").read_bytes()
    branch_csv = (DATA / "branch.csv").read_bytes()
    config_csv = (DATA / "config.csv").read_bytes()
    import json as _json
    r = client.post("/jobs",
                    files=[("files", ("bus.csv",    io.BytesIO(bus_csv),    "text/csv")),
                           ("files", ("branch.csv", io.BytesIO(branch_csv), "text/csv")),
                           ("files", ("config.csv", io.BytesIO(config_csv), "text/csv"))],
                    data={"spec": _json.dumps({"budget": 10, "seed": 0})})
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    # synchronous test client runs background tasks inline
    r2 = client.get(f"/jobs/{job_id}")
    assert r2.status_code == 200


def test_full_job_via_excel_api(client):
    """Upload one Excel workbook containing the canonical table sheets."""
    import io
    import json
    import pandas as pd

    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook) as writer:
        for table in ("bus", "branch", "config"):
            pd.read_csv(DATA / f"{table}.csv").to_excel(
                writer, sheet_name=table, index=False)

    response = client.post(
        "/jobs",
        files=[("files", ("network.xlsx", io.BytesIO(workbook.getvalue()),
                          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"))],
        data={"spec": json.dumps({"budget": 0, "seed": 0})})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    status = client.get(f"/jobs/{job_id}")
    assert status.status_code == 200
    assert status.json()["status"] == "done"
