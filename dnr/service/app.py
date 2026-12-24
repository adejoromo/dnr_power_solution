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
from dnr.schema.contract import V_BAND
import shutil
import uuid
from pathlib import Path, PurePosixPath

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


def _safe_upload_name(raw: str | None) -> str:
    """Reduce a client-supplied filename to a plain file name.

    Only the last path component is kept (Windows and POSIX separators are
    both treated as separators), so "../../x.csv" or "/etc/x" cannot escape
    the job's upload directory.
    """
    name = PurePosixPath((raw or "").replace("\\", "/")).name
    if name in ("", ".", ".."):
        raise HTTPException(status_code=400,
                            detail=f"invalid upload file name: {raw!r}")
    return name


@app.post("/jobs", status_code=202)
async def create_job(background_tasks: BackgroundTasks,
                     files: list[UploadFile] = File(...),
                     spec: str = Form(default="{}")):
    """ALG 24: accept upload, quick header validation, enqueue job."""
    job_id = str(uuid.uuid4())[:8]
    upload_dir = UPLOADS_DIR / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    # validate every name before writing anything, so a bad name leaves no partial upload
    safe_names = [_safe_upload_name(uf.filename) for uf in files]
    base = upload_dir.resolve()
    for uf, name in zip(files, safe_names):
        dest = (upload_dir / name).resolve()
        if dest.parent != base:               # defence in depth
            shutil.rmtree(upload_dir)
            raise HTTPException(status_code=400, detail="invalid upload file name")
        with open(dest, "wb") as f:
            shutil.copyfileobj(uf.file, f)

    # Accept either the three CSV tables, one workbook, or a ZIP containing them.
    names = {n.lower() for n in safe_names}
    required = {"bus.csv", "branch.csv", "config.csv"}
    has_csv_tables = required.issubset(names)
    has_excel = any(Path(name).suffix.lower() == ".xlsx" for name in names)
    has_zip = any(Path(name).suffix.lower() == ".zip" for name in names)
    if not (has_csv_tables or has_excel or has_zip):
        shutil.rmtree(upload_dir)
        raise HTTPException(
            status_code=400,
            detail=("Upload bus.csv, branch.csv and config.csv, one .xlsx "
                    "workbook with bus, branch, and config sheets, or a .zip "
                    "archive containing either format."))

    try:
        spec_dict = json.loads(spec)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="spec must be valid JSON")

    job_spec = JobSpec(upload_path=str(upload_dir), job_id=job_id,
                       mode=spec_dict.get("mode", "zero_shot"),
                       checkpoint=spec_dict.get("checkpoint", ""),
                       band=tuple(spec_dict.get("band", V_BAND)),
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
