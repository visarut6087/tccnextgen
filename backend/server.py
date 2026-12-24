"""FastAPI server for DramaRAG Agentic Studio."""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .core.srt_parser import parse_srt
from .db import StudioDB
from .excel import build_template_xlsx, parse_glossary_upload
from .pipeline import ENV_PATH, PROJECT, JobRunner, build_srt_text, write_output_srt

INPUT_DIR = PROJECT / "input"
OUTPUT_DIR = PROJECT / "output"
DB_PATH = PROJECT / "backend" / "data" / "studio_app.sqlite"
WEB_OUT = PROJECT / "frontend" / "out"


def _safe_name(name: str) -> str:
    clean = Path(name).name
    if not clean or clean in {".", ".."} or not clean.lower().endswith(".srt"):
        raise HTTPException(422, "ชื่อไฟล์ต้องลงท้ายด้วย .srt และไม่มี path ซ้อน")
    return clean


def _safe_path(base: Path, name: str) -> Path:
    clean = _safe_name(name)
    target = (base / clean).resolve()
    if target.parent != base.resolve():
        raise HTTPException(422, "ไม่อนุญาตให้เข้าถึงไฟล์นอกโฟลเดอร์")
    return target


class StartJobReq(BaseModel):
    input_file: str
    output_file: str | None = None
    series: str = "default"
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    max_tokens: int = Field(default=512, ge=64, le=2048)
    context_window: int = Field(default=3, ge=0, le=8)
    concurrency: int = Field(default=3, ge=1, le=4)
    scene_gap_ms: int = Field(default=6000, ge=1000, le=30000)
    enable_prepass_glossary: bool = True
    enable_scene_summary: bool = True
    enable_selective_critic: bool = True


class GlossaryItem(BaseModel):
    series: str = "default"
    zh: str = Field(min_length=1, max_length=60)
    th: str = Field(min_length=1, max_length=120)
    entity_type: Literal["character", "organization", "location", "term"] = "character"
    policy: Literal["transliterate", "translate", "keep"] = "transliterate"
    notes: str = Field(default="", max_length=200)
    locked: bool = True


class CueEditReq(BaseModel):
    final_th: str = Field(max_length=2000)


class FileSaveReq(BaseModel):
    folder: Literal["input", "output"]
    name: str
    content: str


def create_app() -> FastAPI:
    load_dotenv(ENV_PATH, override=False, encoding="utf-8-sig", interpolate=False)
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    db = StudioDB(DB_PATH)
    runner = JobRunner(db, INPUT_DIR, OUTPUT_DIR)

    app = FastAPI(title="DramaRAG Agentic Studio", docs_url="/api/docs")

    # ---- Config & Health ----
    @app.get("/api/config")
    def get_config():
        load_dotenv(ENV_PATH, override=False, encoding="utf-8-sig", interpolate=False)
        url = os.environ.get("OLLAMA_URL", "")
        return {
            "model": os.environ.get("OLLAMA_MODEL", ""),
            "endpoint": url,
            "api_key_set": bool(os.environ.get("OLLAMA_API_KEY")),
            "env_file": str(ENV_PATH),
            "db_path": str(DB_PATH),
            "input_dir": str(INPUT_DIR),
            "output_dir": str(OUTPUT_DIR),
            "active_job_id": runner.active_job_id,
            "defaults": {
                "temperature": float(os.environ.get("TEMPERATURE") or 0.2),
                "concurrency": int(os.environ.get("API_CONCURRENCY") or 3),
                "context_window": 3,
                "scene_gap_ms": 6000,
            },
        }

    # ---- Files (input/ & output/) ----
    @app.get("/api/files")
    def list_files():
        def scan(folder: Path):
            items = []
            for p in sorted(folder.glob("*.srt"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    cues, _ = parse_srt(p, "local", p.stem)
                    cue_count = len(cues)
                except Exception:
                    cue_count = 0
                items.append({
                    "name": p.name,
                    "size": p.stat().st_size,
                    "cues": cue_count,
                    "modified": p.stat().st_mtime,
                })
            return items

        return {"input": scan(INPUT_DIR), "output": scan(OUTPUT_DIR)}

    @app.post("/api/files/upload")
    async def upload_srt(file: UploadFile = File(...), folder: Literal["input", "output"] = Form("input")):
        base = INPUT_DIR if folder == "input" else OUTPUT_DIR
        target = _safe_path(base, file.filename or "")
        data = await file.read(20_000_001)
        if not data or len(data) > 20_000_000:
            raise HTTPException(422, "ไฟล์ต้องไม่ว่างและขนาดไม่เกิน 20 MB")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(422, "ไฟล์ .srt ต้องเป็น UTF-8") from exc
        target.write_text(text, encoding="utf-8")
        cues, issues = parse_srt(target, "local", target.stem)
        return {"name": target.name, "folder": folder, "cues": len(cues), "issues": len(issues)}

    @app.get("/api/files/{folder}/{name}")
    def read_srt_file(folder: Literal["input", "output"], name: str):
        base = INPUT_DIR if folder == "input" else OUTPUT_DIR
        target = _safe_path(base, name)
        if not target.is_file():
            raise HTTPException(404, "ไม่พบไฟล์")
        text = target.read_text(encoding="utf-8-sig")
        cues, issues = parse_srt(target, "local", target.stem)
        return {"name": target.name, "folder": folder, "content": text, "cues": cues, "issues": len(issues)}

    @app.put("/api/files/save")
    def save_srt_file(req: FileSaveReq):
        base = INPUT_DIR if req.folder == "input" else OUTPUT_DIR
        target = _safe_path(base, req.name)
        tmp = target.with_suffix(".srt.tmp")
        tmp.write_text(req.content, encoding="utf-8")
        tmp.replace(target)
        return {"ok": True, "name": target.name, "folder": req.folder}

    @app.get("/api/files/{folder}/{name}/download")
    def download_srt_file(folder: Literal["input", "output"], name: str):
        base = INPUT_DIR if folder == "input" else OUTPUT_DIR
        target = _safe_path(base, name)
        if not target.is_file():
            raise HTTPException(404, "ไม่พบไฟล์")
        return FileResponse(target, filename=target.name, media_type="application/x-subrip")

    # ---- Jobs ----
    @app.get("/api/jobs")
    def list_jobs():
        rows = db.query("SELECT * FROM jobs ORDER BY updated_at DESC LIMIT 30")
        for r in rows:
            r["parameters"] = json.loads(r["parameters"] or "{}")
            r["percent"] = round((r["completed_cues"] / r["total_cues"] * 100), 1) if r["total_cues"] else 0.0
        return rows

    @app.post("/api/jobs")
    def create_and_start_job(req: StartJobReq):
        src = _safe_path(INPUT_DIR, req.input_file)
        if not src.is_file():
            raise HTTPException(404, f"ไม่พบไฟล์ input/{req.input_file}")
        out_name = _safe_name(req.output_file) if req.output_file else f"{src.stem}_th.srt"
        job_id = str(uuid.uuid4())[:8]
        db.execute(
            """INSERT INTO jobs (id, series, input_file, output_file, status, stage, parameters)
               VALUES (?,?,?,?, 'idle', 'queued', ?)""",
            (job_id, req.series.strip() or "default", src.name, out_name, json.dumps(req.model_dump(), ensure_ascii=False)),
        )
        if not runner.start_job(job_id):
            raise HTTPException(409, "มีงานกำลังทำงานอยู่แล้ว กรุณารอหรือกดหยุดก่อน")
        return {"id": job_id, "status": "starting", "output_file": out_name}

    @app.get("/api/jobs/{job_id}")
    def get_job_detail(job_id: str, limit: int = Query(default=40, ge=1, le=500)):
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(404, "ไม่พบงาน")
        job["percent"] = round((job["completed_cues"] / job["total_cues"] * 100), 1) if job["total_cues"] else 0.0
        latest = db.query(
            """SELECT * FROM job_cues WHERE job_id=? AND status IN ('done','edited','error')
               ORDER BY updated_at DESC, position DESC LIMIT ?""",
            (job_id, limit),
        )
        for c in latest:
            c["flags"] = json.loads(c["flags"] or "[]")
            c["glossary_hit"] = json.loads(c["glossary_hit"] or "[]")
        return {"job": job, "latest_logs": latest}

    @app.get("/api/jobs/{job_id}/cues")
    def get_job_cues(job_id: str):
        cues = db.query("SELECT * FROM job_cues WHERE job_id=? ORDER BY position ASC", (job_id,))
        for c in cues:
            c["flags"] = json.loads(c["flags"] or "[]")
            c["glossary_hit"] = json.loads(c["glossary_hit"] or "[]")
        return cues

    @app.get("/api/jobs/{job_id}/scenes")
    def get_job_scenes(job_id: str):
        return db.query("SELECT * FROM scenes WHERE job_id=? ORDER BY scene_index ASC", (job_id,))

    @app.put("/api/jobs/{job_id}/cues/{position}")
    def edit_job_cue(job_id: str, position: int, req: CueEditReq):
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(404, "ไม่พบงาน")
        updated = db.execute(
            """UPDATE job_cues SET final_th=?, status='edited', user_edited=1,
               updated_at=datetime('now','localtime') WHERE job_id=? AND position=?""",
            (req.final_th.strip(), job_id, position),
        )
        if not updated:
            raise HTTPException(404, "ไม่พบ cue")
        cues = db.query("SELECT * FROM job_cues WHERE job_id=? ORDER BY position ASC", (job_id,))
        write_output_srt(OUTPUT_DIR / job["output_file"], cues)
        return {"ok": True, "output_file": job["output_file"]}

    @app.post("/api/jobs/{job_id}/{action}")
    def control_job(job_id: str, action: Literal["pause", "cancel", "resume"]):
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(404, "ไม่พบงาน")
        if action in ("pause", "cancel"):
            mode = "paused" if action == "pause" else "cancelled"
            if not runner.request_stop(mode):
                db.execute("UPDATE jobs SET status=?, updated_at=datetime('now','localtime') WHERE id=?", (mode, job_id))
            return {"ok": True, "requested": mode}
        if not runner.start_job(job_id):
            raise HTTPException(409, "มีงานกำลังทำงานอยู่แล้ว")
        return {"ok": True, "status": "resuming"}

    @app.get("/api/jobs/{job_id}/export")
    def export_job_srt(job_id: str):
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(404, "ไม่พบงาน")
        cues = db.query("SELECT * FROM job_cues WHERE job_id=? ORDER BY position ASC", (job_id,))
        out_path = OUTPUT_DIR / job["output_file"]
        write_output_srt(out_path, cues)
        return FileResponse(out_path, filename=out_path.name, media_type="application/x-subrip")

    # ---- Glossary & Excel ----
    @app.get("/api/glossary")
    def list_glossary(series: str = "default"):
        return db.get_glossary(series)

    @app.post("/api/glossary")
    def add_glossary_item(item: GlossaryItem):
        action = db.upsert_glossary(
            series=item.series, zh=item.zh, th=item.th,
            entity_type=item.entity_type, policy=item.policy,
            notes=item.notes, source="manual", locked=int(item.locked),
            overwrite_locked=True,
        )
        return {"ok": True, "action": action}

    @app.put("/api/glossary/{item_id}")
    def update_glossary_item(item_id: int, item: GlossaryItem):
        existing = db.one("SELECT id, series FROM glossary WHERE id=?", (item_id,))
        if not existing:
            raise HTTPException(404, "ไม่พบรายการ")
        zh, th = item.zh.strip(), item.th.strip()
        if not zh or not th:
            raise HTTPException(422, "กรุณากรอกคำจีนและคำไทยให้ครบ")
        dup = db.one(
            "SELECT id FROM glossary WHERE series=? AND zh=? AND id!=?",
            (existing["series"], zh, item_id),
        )
        if dup:
            raise HTTPException(409, f"มีคำจีน '{zh}' อยู่ในรายการแล้ว")
        db.execute(
            """UPDATE glossary SET zh=?, th=?, entity_type=?, policy=?, notes=?, locked=?,
               source='manual', updated_at=datetime('now','localtime') WHERE id=?""",
            (zh, th, item.entity_type, item.policy, item.notes.strip(), int(item.locked), item_id),
        )
        return {"ok": True, "id": item_id}

    @app.delete("/api/glossary/{item_id}")
    def delete_glossary_item(item_id: int):
        deleted = db.execute("DELETE FROM glossary WHERE id=?", (item_id,))
        if not deleted:
            raise HTTPException(404, "ไม่พบรายการ")
        return {"ok": True}

    @app.post("/api/glossary/{item_id}/toggle-lock")
    def toggle_glossary_lock(item_id: int):
        row = db.one("SELECT locked FROM glossary WHERE id=?", (item_id,))
        if not row:
            raise HTTPException(404, "ไม่พบรายการ")
        new_val = 0 if row["locked"] else 1
        db.execute("UPDATE glossary SET locked=?, updated_at=datetime('now','localtime') WHERE id=?", (new_val, item_id))
        return {"ok": True, "locked": bool(new_val)}

    @app.post("/api/glossary/import")
    async def import_glossary_excel(file: UploadFile = File(...), series: str = Form("default")):
        data = await file.read(10_000_001)
        if not data:
            raise HTTPException(422, "ไฟล์ว่าง")
        try:
            items = parse_glossary_upload(file.filename or "", data)
        except Exception as exc:
            raise HTTPException(422, f"อ่านไฟล์ Excel/CSV ไม่สำเร็จ: {exc}") from exc
        counts = {"inserted": 0, "updated": 0, "skipped": 0}
        for e in items:
            act = db.upsert_glossary(
                series=series.strip() or "default",
                zh=e["zh"], th=e["th"], entity_type=e["entity_type"],
                policy=e["policy"], notes=e["notes"], source="excel",
                locked=e["locked"], overwrite_locked=True,
            )
            counts[act if act in counts else "skipped"] += 1
        return {"ok": True, "total_parsed": len(items), **counts}

    @app.get("/api/glossary/template")
    def download_glossary_template(series: str = "default"):
        rows = db.get_glossary(series)
        xlsx = build_template_xlsx(rows if rows else None)
        return Response(
            content=xlsx,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="glossary_template.xlsx"'},
        )

    if WEB_OUT.is_dir():
        app.mount("/", StaticFiles(directory=str(WEB_OUT), html=True), name="web")
    return app


app = create_app()
