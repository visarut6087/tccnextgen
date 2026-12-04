import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Thread
from typing import Literal
from uuid import UUID, uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from core.alignment import align
from core.dataset import episode_index, episode_key, open_pilot
from core.srt_parser import parse_srt
from core.storage import digest, read_json, read_rows
from research_pipeline.corpus import normalized
from research_pipeline.inference import RAG
from research_pipeline.study import ModelUnavailable, StageBlocked, open_retriever, retrieval_model
from run_experiment import ENV_PATH, PROJECT
from studio.store import Store

CFG = Literal["B0", "B1", "B2", "B3", "B4", "B5", "B6", "validated"]
STAGES = Literal["run-all", "benchmark-embedding-translation", "run-rag", "run-agentic",
                 "learn-errors", "optimize", "run-optimized", "final-test", "build-knowledge", "train-ranker"]
REPORTS = {"report_bundle.zip", "all_experiments.csv", "all_experiments.json",
           "evaluation_report.md", "final_research_report.md"}


class Run(BaseModel):
    stage: STAGES
    max_calls: int = Field(default=250, ge=2, le=250)
    max_tokens: int = Field(default=1000000, ge=1000, le=1000000)
    max_seconds: int = Field(default=900, ge=30, le=900)


class Translation(BaseModel):
    episode: UUID
    configuration: CFG
    max_calls: int = Field(default=250, ge=2, le=250)


class Review(BaseModel):
    translation: str = Field(max_length=4000)
    decision: Literal["approved", "rejected", "draft"]


def optional(path, default):
    return read_json(path) if path.is_file() else default


def timestamp(ms):
    seconds, remainder = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{remainder:03d}"


def create_app(project=PROJECT):
    load_dotenv(ENV_PATH, override=False, encoding="utf-8-sig", interpolate=False)
    research, reports = project / "research", project / "reports"
    root = research / "studio"
    store = Store(root / "studio.sqlite")
    api = FastAPI(title="DramaRAG Studio", docs_url=None, redoc_url=None)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    def upload(episode):
        item = store.one("SELECT * FROM uploads WHERE id=?", (str(episode),))
        if item is None:
            raise HTTPException(404, "Subtitle file not found.")
        return item

    def source(episode):
        upload(episode)
        return parse_srt(root / "uploads" / f"{episode}.srt", "studio", str(episode))

    @api.get("/api/status")
    def status():
        env = optional(reports / "environment_report.json", {})
        return {
            "model": os.environ.get("OLLAMA_MODEL"),
            "api": optional(reports / "api_probe.json", {}).get("chat"),
            "gpu": env.get("nvidia_driver"),
            "splits": optional(research / "dataset/split_manifest.json", {}).get("counts", {}),
            "knowledge": optional(research / "knowledge/current.json", {}).get("counts", {}),
            "stages": optional(research / "stage_status.json", {}),
            "baseline": {config.name: optional(config / "checkpoint.json", {})
                         for config in sorted((project / "experiments").glob("B[0-6]")) if config.is_dir()},
            "selection": {name: item.get("experiment_id") for name in ("baseline", "rag", "agentic", "optimization")
                          if (item := optional(research / "selection" / f"{name}.json", {}))},
        }

    @api.get("/api/uploads")
    def uploads():
        return store.read("SELECT * FROM uploads ORDER BY name,id")

    @api.post("/api/uploads", status_code=201)
    async def add_upload(kind: Literal["chinese", "gold"] = Form(...), file: UploadFile = File(...)):
        filename = Path(file.filename or "").name
        contents = await file.read(5_000_001)
        if not filename.lower().endswith(".srt") or not 0 < len(contents) <= 5_000_000:
            raise HTTPException(422, "Choose a nonempty .srt file up to 5 MB.")
        episode = str(uuid4())
        dest = root / "uploads" / f"{episode}.srt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            contents.decode("utf-8-sig")
            dest.write_bytes(contents)
            cues, issues = parse_srt(dest, "studio", episode)
            if not cues:
                raise ValueError("No valid SRT cues.")
            store.write("INSERT INTO uploads VALUES (?,?,?,?,?)",
                        (episode, filename, kind, len(cues), len(issues)))
        except (UnicodeError, ValueError) as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(422, "The file must contain valid UTF-8 SRT cues.") from exc
        return upload(episode)

    @api.get("/api/alignment")
    def alignment(chinese: UUID, gold: UUID):
        if upload(chinese)["kind"] != "chinese" or upload(gold)["kind"] != "gold":
            raise HTTPException(422, "Select a Chinese source and a Thai Gold file.")
        zh, zh_issues = source(chinese)
        th, th_issues = source(gold)
        groups = list(align(zh, th, .75))
        issues = zh_issues + th_issues
        rejected = [group for group in groups if group["review_reason"]]
        return {"eligible": sum(group["shape"] == "1:1" and not group["review_reason"] for group in groups),
                "groups": len(groups), "rejected": len(rejected), "examples": rejected[:20], "parse_issues": issues[:20]}

    @api.get("/api/search")
    def search(text: str, model: Literal["E0", "E1", "E2"] | None = None):
        if not 0 < len(text.strip()) <= 500:
            raise HTTPException(422, "Enter a Chinese query up to 500 characters.")
        try:
            with open_retriever(research, retrieval_model(research, model)) as (retriever, _):
                return retriever.search({"target_zh": text, "previous_zh": [], "next_zh": []}, RAG["R4"])
        except (OSError, ValueError, StageBlocked, ModelUnavailable, RuntimeError):
            raise HTTPException(409, "Search is unavailable while the index is missing or in use.") from None

    def run_job(job, kind, parameters):
        if kind == "translate":
            command = ["-m", "studio.worker", str(root), parameters["episode"], parameters["configuration"],
                       str(parameters["max_calls"]), "1000000", "900"]
        else:
            stage = parameters["stage"]
            command = ["run_experiment.py", stage]
            if stage not in {"build-knowledge", "train-ranker"}:
                command += ["--resume", "--max-api-calls", str(parameters["max_calls"]),
                            "--max-tokens", str(parameters["max_tokens"]), "--max-runtime",
                            str(parameters["max_seconds"])]
        stop = root / "jobs" / f"{job}.stop"
        log = root / "jobs" / f"{job}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "DRAMARAG_STOP_FILE": str(stop)}
        with log.open("ab") as stream:
            try:
                result = subprocess.run([sys.executable, "-u", *command], cwd=project, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT)
                completed = result.returncode == 0
            except OSError:
                completed = False
        current = store.one("SELECT status FROM jobs WHERE id=?", (job,))["status"]
        state = {"pausing": "paused", "cancelling": "cancelled"}.get(current, "complete" if completed else "blocked")
        store.write("UPDATE jobs SET status=?,updated=CURRENT_TIMESTAMP WHERE id=?", (state, job))

    def start(kind, parameters, job=None):
        job = job or str(uuid4())
        if not store.claim(job, kind, parameters):
            raise HTTPException(409, "A Studio job is already active.")
        (root / "jobs" / f"{job}.stop").unlink(missing_ok=True)
        Thread(target=run_job, args=(job, kind, parameters), daemon=True).start()
        return {"id": job, "status": "running"}

    @api.get("/api/jobs")
    def jobs():
        rows = store.read("SELECT * FROM jobs ORDER BY updated DESC")
        return [{**row, "parameters": json.loads(row["parameters"])} for row in rows]

    @api.post("/api/jobs", status_code=202)
    def new_job(run: Run):
        return start("research", run.model_dump())

    @api.post("/api/translate", status_code=202)
    def translate(run: Translation):
        if upload(run.episode)["kind"] != "chinese":
            raise HTTPException(422, "Select a Chinese source file.")
        return start("translate", run.model_dump(mode="json"))

    @api.post("/api/jobs/{job}/{action}", status_code=202)
    def control(job: UUID, action: Literal["pause", "cancel", "resume"]):
        item = store.one("SELECT * FROM jobs WHERE id=?", (str(job),))
        if item is None:
            raise HTTPException(404, "Job not found.")
        if action == "resume":
            if item["status"] not in ("paused", "blocked", "cancelled"):
                raise HTTPException(409, "Only a stopped job can resume.")
            return start(item["kind"], json.loads(item["parameters"]), str(job))
        next_state = "pausing" if action == "pause" else "cancelling"
        if not store.write("UPDATE jobs SET status=? WHERE id=? AND status='running'", (next_state, str(job))):
            raise HTTPException(409, "The job is not running.")
        (root / "jobs").mkdir(parents=True, exist_ok=True)
        (root / "jobs" / f"{job}.stop").touch()
        return {"id": str(job), "status": next_state}

    @api.get("/api/episode/{episode}")
    def episode_rows(episode: UUID, configuration: CFG = "B0"):
        cues, issues = source(episode)
        predictions = {item["sample_id"]: item for item in read_rows(
            root / "translations" / str(episode) / configuration / "predictions.jsonl")}
        reviews = {item["position"]: item for item in store.read(
            "SELECT * FROM reviews WHERE episode=?", (str(episode),))}
        return {"issues": issues[:20], "cues": [
            {**cue, "prediction": predictions.get(str(cue["position"])), "review": reviews.get(cue["position"])}
            for cue in cues]}

    @api.put("/api/episode/{episode}/review/{position}")
    def review(episode: UUID, position: int, item: Review):
        cues, _ = source(episode)
        if not any(cue["position"] == position for cue in cues):
            raise HTTPException(404, "Cue not found.")
        if item.decision == "approved" and not item.translation.strip():
            raise HTTPException(422, "An approved cue needs Thai subtitle text.")
        store.write("""
            INSERT INTO reviews (episode,position,translation,decision) VALUES (?,?,?,?)
            ON CONFLICT(episode,position) DO UPDATE SET translation=excluded.translation,
                decision=excluded.decision, updated=CURRENT_TIMESTAMP
        """, (str(episode), position, item.translation.strip(), item.decision))
        return {"status": item.decision}

    @api.get("/api/episode/{episode}/export")
    def export(episode: UUID, configuration: CFG = "B0", review_only: bool = False):
        results = []
        for cue in episode_rows(episode, configuration)["cues"]:
            human = cue["review"] or {}
            prediction = cue["prediction"] or {}
            approved = human.get("decision") == "approved"
            if review_only and approved:
                continue
            reviewed_text = human.get("translation") if approved or review_only else None
            text = reviewed_text or prediction.get("prediction_th") or ""
            if not text and not review_only:
                raise HTTPException(409, "Complete the translation before exporting the full Thai episode.")
            start, end = timestamp(cue["start_time"]), timestamp(cue["end_time"])
            clean = "\n".join(line for line in text.splitlines() if line.strip())
            results.append(f"{cue['cue_id']}\n{start} --> {end}\n{clean}\n")
        filename = "review.srt" if review_only else "thai.srt"
        return Response("\n".join(results), media_type="application/x-subrip",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    @api.get("/api/results")
    def results():
        return {"metrics": optional(reports / "all_experiments.json", []),
                "ranker": optional(research / "reports/retrieval_ranker_report.json", {}),
                "optimization": read_rows(research / "reports/optimization_history.jsonl"),
                "rules": read_rows(research / "reports/learned_rules.jsonl"),
                "rejected_rules": read_rows(research / "reports/rejected_rules.jsonl"),
                "files": sorted(name for name in REPORTS if (reports / name).is_file())}

    @api.get("/api/feedback/export")
    def feedback():
        corpus = research / "dataset"
        blocked = set()
        timeline = corpus / "aligned/episode_chinese.jsonl"
        if timeline.exists():
            episodes = episode_index(timeline, "chinese")
            for label in ("development", "validation", "test"):
                ranges = {(episode_key(row), *row["scope"]) for row in read_rows(corpus / f"splits/{label}.jsonl")}
                blocked.update(normalized(cue["original_text"]) for key, a, b in ranges
                               for cue in episodes[key][a:b])
        pilot_manifest = project / "dataset/splits/pilot_manifest.json"
        if pilot_manifest.exists():
            _, pilot, episodes = open_pilot(project / "dataset")
            blocked.update(normalized(cue["original_text"])
                           for key in {episode_key(row) for row in pilot} for cue in episodes[key])
        accepted = []
        skipped = 0
        cues_by_episode = {}
        for row in store.read("SELECT * FROM reviews WHERE decision='approved' ORDER BY episode,position"):
            episode = row["episode"]
            if upload(episode)["kind"] != "chinese":
                skipped += 1
                continue
            if episode not in cues_by_episode:
                cues_by_episode[episode] = {cue["position"]: cue for cue in source(episode)[0]}
            cue = cues_by_episode[episode][row["position"]]
            if normalized(cue["original_text"]) in blocked:
                skipped += 1
                continue
            accepted.append({"source_id": episode, "cue_id": cue["cue_id"], "source": cue["original_text"],
                             "target": row["translation"], "provenance": "human_approved_studio"})
        result = {"version": digest(accepted), "candidates": accepted, "heldout_or_ineligible": skipped}
        return Response(json.dumps(result, ensure_ascii=False), media_type="application/json",
                        headers={"Content-Disposition": 'attachment; filename="feedback_candidates.json"'})

    @api.get("/api/reports/{name}")
    def report(name: str):
        if name not in REPORTS or not (reports / name).is_file():
            raise HTTPException(404, "Report not found.")
        return FileResponse(reports / name, filename=name)

    web = project / "studio/web/out"
    if web.is_dir():
        api.mount("/", StaticFiles(directory=web, html=True))
    return api


app = create_app()
