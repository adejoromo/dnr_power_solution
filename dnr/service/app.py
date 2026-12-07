"""ALG 24-25: FastAPI job API and async worker.

Upload-job-poll pattern (Concept C25): POST /jobs accepts the file set and
job spec, returns a job_id immediately with 202; a background worker calls
run_job; GET /jobs/{id} polls status; GET /jobs/{id}/report returns the
finished Report JSON; /report/export produces PDF or CSV.
Validation failures return precise, actionable 400 messages.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from dnr.service.jobs import JobSpec, JobStatus, enqueue, get_status, run_job

UPLOADS_DIR = Path(__file__).resolve().parents[2] / "uploads"
REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"
STATIC_DIR  = Path(__file__).resolve().parent / "static"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="DNR PPO-MoE", version="0.1.0")

# serve the static single-page UI (ALG 25)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse({"service": "DNR PPO-MoE", "version": "0.1.0"})


@app.post("/jobs", status_code=202)
async def create_job(background_tasks: BackgroundTasks,
                     files: list[UploadFile] = File(...),
                     spec: str = Form(default="{}")):
    """ALG 24: accept upload, quick header validation, enqueue job."""
    job_id = str(uuid.uuid4())[:8]
    upload_dir = UPLOADS_DIR / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    for uf in files:
        dest = upload_dir / uf.filename
        with open(dest, "wb") as f:
            shutil.copyfileobj(uf.file, f)

    # quick header check: at least bus.csv, branch.csv, config.csv
    names = {f.filename.lower() for f in files}
    required = {"bus.csv", "branch.csv", "config.csv"}
    missing = required - names
    if missing:
        shutil.rmtree(upload_dir)
        raise HTTPException(
            status_code=400,
            detail=(f"Missing files: {sorted(missing)}. "
                    f"Upload bus.csv, branch.csv and config.csv "
                    f"(or use column aliases — see /docs)."))

    try:
        spec_dict = json.loads(spec)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="spec must be valid JSON")

    job_spec = JobSpec(upload_path=str(upload_dir), job_id=job_id,
                       mode=spec_dict.get("mode", "zero_shot"),
                       checkpoint=spec_dict.get("checkpoint", ""),
                       budget=int(spec_dict.get("budget", 100)),
                       seed=int(spec_dict.get("seed", 0)))
    enqueue(job_spec)
    background_tasks.add_task(_run_in_background, job_spec)
    return {"job_id": job_id, "status": "queued"}


async def _run_in_background(spec: JobSpec):
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _run_sync, spec)


def _run_sync(spec: JobSpec):
    try:
        run_job(spec)
    except Exception as e:
        status = get_status(spec.job_id)
        if status:
            status.status = "failed"
            status.reason = str(e)


@app.get("/jobs/{job_id}")
async def job_status(job_id: str):
    """ALG 24: poll status."""
    s = get_status(job_id)
    if s is None:
        raise HTTPException(status_code=404, detail=f"job {job_id} not found")
    return {"job_id": s.job_id, "status": s.status, "stage": s.stage,
            "reason": s.reason}


@app.get("/jobs/{job_id}/report")
async def job_report(job_id: str):
    """ALG 24: return the finished report."""
    s = get_status(job_id)
    if s is None:
        raise HTTPException(status_code=404, detail=f"job {job_id} not found")
    if s.status == "failed":
        raise HTTPException(status_code=422,
                            detail=f"job failed: {s.reason}")
    if s.status != "done" or s.report is None:
        raise HTTPException(status_code=202,
                            detail=f"job {s.status} — try again shortly")
    return JSONResponse(s.report)


@app.get("/jobs/{job_id}/report/export")
async def export_report(job_id: str, format: str = "json"):
    """ALG 24: export report as json, csv, or pdf."""
    s = get_status(job_id)
    if s is None or s.report is None:
        raise HTTPException(status_code=404, detail="report not ready")
    if format == "json":
        path = REPORTS_DIR / f"{job_id}.json"
        path.write_text(json.dumps(s.report, indent=2), encoding="utf-8")
        return FileResponse(str(path), media_type="application/json",
                            filename=f"report_{job_id}.json")
    if format == "csv":
        import csv, io
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["metric", "before", "after"])
        b, a = s.report["before"], s.report["after"]
        for k in b:
            w.writerow([k, b[k], a[k]])
        path = REPORTS_DIR / f"{job_id}.csv"
        path.write_text(buf.getvalue(), encoding="utf-8")
        return FileResponse(str(path), media_type="text/csv",
                            filename=f"report_{job_id}.csv")
    if format == "pdf":
        try:
            from dnr.report.plots import to_png
            png = to_png(s.report, None, None, None)
            if png:
                path = REPORTS_DIR / f"{job_id}.png"
                path.write_bytes(png)
                return FileResponse(str(path), media_type="image/png",
                                    filename=f"report_{job_id}.png")
        except Exception:
            pass
        raise HTTPException(status_code=501,
                            detail="PDF export requires matplotlib")
    raise HTTPException(status_code=400,
                        detail=f"format must be json|csv|pdf, got {format!r}")
