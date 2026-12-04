from argparse import Namespace
import json
import os
from pathlib import Path
import sys
import time

from core.config import environment_int, settings_from
from core.dataset import episode_key, input_pairs, open_pilot
from core.remote_client import RemoteError
from core.srt_parser import parse_srt
from core.storage import json_text, read_json, write_json

from .audit import source_audit
from .corpus import fingerprint, freeze_corpus, load_corpus
from .learning import learn, optimize
from .memory import build, load as load_memory
from .ranking import train_ranker
from .reporting import research_report
from .retrieval import MODELS, benchmark
from .study import (StageBlocked, baseline, embedding_downstream, final_test, load_source, open_retriever, recipes_for,
                    retrieval_model, run_stage, study_client)

REMOTE_COMMANDS = {
    "run-rag", "run-agentic", "learn-errors", "optimize", "run-optimized", "final-test",
    "benchmark-embedding-translation", "run-all",
}
COMMANDS = REMOTE_COMMANDS | {
    "status", "audit", "build-knowledge", "benchmark-embeddings", "research-report", "train-ranker"}


def add_commands(commands, shared, positive_int):
    commands.add_parser("status", parents=[shared])
    audit = commands.add_parser("audit", parents=[shared])
    input_arguments(audit)
    commands.add_parser("build-knowledge", parents=[shared])
    commands.add_parser("research-report", parents=[shared])
    ranker = commands.add_parser("train-ranker", parents=[shared])
    ranker.add_argument("--limit", type=positive_int, default=200)
    ranker.add_argument("--embedding-model", choices=tuple(MODELS))
    embeddings = commands.add_parser("benchmark-embeddings", parents=[shared])
    embeddings.add_argument("--embedding-models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    embeddings.add_argument("--limit", type=positive_int, default=200)
    embeddings.add_argument("--resume", action="store_true")
    embeddings.add_argument("--allow-model-download", action="store_true")
    for name in sorted(REMOTE_COMMANDS):
        command = commands.add_parser(name, parents=[shared])
        command.add_argument("--max-api-calls", type=positive_int, default=250)
        command.add_argument("--max-tokens", type=positive_int, default=1_000_000)
        command.add_argument("--max-runtime", type=positive_int, default=900, help="Run budget in seconds")
        command.add_argument("--limit", type=positive_int, default=200)
        command.add_argument("--resume", action="store_true")
        command.add_argument("--skip-comet", action="store_true")
        if name in {"run-rag", "run-agentic", "run-optimized"}:
            command.add_argument("--embedding-model", choices=tuple(MODELS))
        if name in {"optimize", "run-all"}:
            command.add_argument("--trials", type=positive_int)
        if name == "run-all":
            command.add_argument("--pilot-size", type=positive_int, default=200)
            command.add_argument("--allow-model-download", action="store_true")
            input_arguments(command)


def input_arguments(command):
    command.add_argument("--manifest", type=Path)
    command.add_argument("--chinese-dir", type=Path)
    command.add_argument("--gold-dir", type=Path)
    command.add_argument("--seed", type=int)


def execute(args, project, artifacts, dataset):
    root = artifacts / "research"
    if args.command == "run-all":
        return run_all(args, project, artifacts, dataset)
    if args.command in REMOTE_COMMANDS:
        try:
            remote_stage(args.command, args, project, root)
        except (StageBlocked, RemoteError) as exc:
            status_path = root / "stage_status.json"
            stages = read_json(status_path) if status_path.is_file() else {}
            stages[args.command] = {"status": "blocked", "reason": str(exc)}
            write_json(status_path, stages)
            print(f"{args.command}: {exc}")
            return 1
        return 0
    if args.command == "research-report":
        status_path = root / "stage_status.json"
        print(research_report(artifacts, read_json(status_path) if status_path.is_file() else {}, dataset))
        return 0
    if args.command == "train-ranker":
        try:
            print(json_text(rank(root, args.limit, args.embedding_model)))
        except StageBlocked as exc:
            print(str(exc))
            return 1
        return 0
    if args.command == "benchmark-embeddings":
        for model in benchmark(root, args.embedding_models, args.limit,
                               args.resume, args.allow_model_download):
            print(model["model_id"], model["status"], model.get("reason", ""))
        return 0
    if args.command == "build-knowledge":
        print(json_text(build(root, dataset)))
        return 0
    if args.command == "status":
        print(json.dumps(source_audit(project, artifacts, dataset), sort_keys=True))
        return 0
    if args.command != "audit":
        raise ValueError("Unknown research command.")
    if args.manifest and (args.chinese_dir or args.gold_dir):
        raise ValueError("Choose --manifest or the paired input directories.")
    inputs = audit_corpus(args, project, root, dataset)
    source_audit(project, artifacts, dataset, inputs)
    print(artifacts / "reports" / "source_audit.md")
    return 0


def audit_corpus(args, project, root, dataset):
    if args.manifest and (args.chinese_dir or args.gold_dir):
        raise ValueError("Choose --manifest or the paired input directories.")
    if args.manifest or args.chinese_dir or args.gold_dir:
        pairs = input_pairs(args.manifest, args.chinese_dir or dataset / "chinese",
                            args.gold_dir or dataset / "thai_gold")
        try:
            baseline, pilot, episodes = open_pilot(dataset)
        except FileNotFoundError:
            baseline = None
        else:
            baseline = {"pilot_hash": baseline["pilot_hash"], "episode_fingerprints": sorted({
                fingerprint(episodes[key]) for key in {episode_key(sample) for sample in pilot}})}
        settings = settings_from(getattr(args, "settings", project / "configs/settings.json"))
        seed = args.seed if args.seed is not None else environment_int("RANDOM_SEED", 42)
        manifest = freeze_corpus(root / "dataset", root / "reports", pairs,
                                 settings["alignment_overlap"], seed, baseline)
        unpaired = []
        for side, index in (("chinese", 2), ("thai_gold", 3)):
            assigned = {pair[index].resolve() for pair in pairs}
            directories = {path.parent for path in assigned}
            for path in sorted({path for folder in directories for path in folder.iterdir()
                                if path.is_file() and path.suffix.lower() == ".srt"} - assigned):
                try:
                    cues, issues = parse_srt(path, "", "")
                except (UnicodeError, OSError):
                    item = {"file": path.name, "side": side, "status": "unreadable"}
                else:
                    item = {"file": path.name, "side": side, "status": "unpaired",
                            "cue_count": len(cues), "parse_issues": len(issues)}
                unpaired.append(item)
        inventory = {"supplied_pairs": len(pairs), "unpaired_files": unpaired,
                     "split_counts": manifest["counts"]}
        write_json(root / "reports" / "input_inventory.json", inventory)
        return inventory
    return None


def remote_stage(name, args, project, root, client=None):
    client = client or study_client(args)
    if name == "benchmark-embedding-translation":
        return embedding_downstream(args, project, root, client)
    if name == "learn-errors":
        return learn(args, project, root, client)
    if name == "optimize":
        return optimize(args, project, root, client)
    if name == "final-test":
        return final_test(args, project, root, client)
    if name == "run-optimized":
        variants_path = root / "optimization" / "selected_variants.json"
        if not variants_path.is_file():
            raise StageBlocked("Run optimization before starting the comparative experiments.")
        return run_stage(args, project, root, "optimization", read_json(variants_path)["variants"], client=client)
    stage = {"run-rag": "rag", "run-agentic": "agentic"}[name]
    if stage == "rag" and not (root / "selection" / "embedding.json").is_file():
        raise StageBlocked("Run downstream embedding validation before the RAG comparison.")
    return run_stage(args, project, root, stage, recipes_for(root, stage), client=client)


def rank(root, limit, model_id=None, deadline=None):
    model_id = retrieval_model(root, model_id)
    _, development, chinese = load_source(root, "development", limit)
    _, validation, _ = load_source(root, "validation", limit)
    with open_retriever(root, model_id, deadline) as (retriever, vectors):
        return train_ranker(root, retriever, development, validation, chinese, vectors["index_version"])


def cached_comet(project, args):
    settings = settings_from(getattr(args, "settings", project / "configs/settings.json"))
    model = settings["comet_model"]
    if Path(model).is_file():
        return True
    hub = Path(os.environ.get("HF_HOME", str(Path(sys.prefix) / "model_cache"))) / "hub"
    model_cache = hub / ("models--" + model.replace("/", "--"))
    return any(checkpoint.stat().st_size for checkpoint in model_cache.glob("snapshots/*/checkpoints/model.ckpt"))


def run_all(args, project, artifacts, dataset):
    root = artifacts / "research"
    stages = {}
    status_path = root / "stage_status.json"
    deadline = time.monotonic() + args.max_runtime

    def record(name, state, reason=None):
        stages[name] = {"status": state, **({"reason": reason} if reason else {})}
        write_json(status_path, stages)

    def attempt(name, action):
        try:
            if time.monotonic() >= deadline:
                raise StageBlocked("The run runtime budget expired. Resume to continue.")
            result = action()
        except (StageBlocked, RemoteError, OSError, ValueError, ImportError) as exc:
            reason = str(exc) if isinstance(exc, (StageBlocked, RemoteError)) else type(exc).__name__
            record(name, "blocked", reason)
            print(f"{name}: {reason}")
            return None
        record(name, "complete")
        return result

    def dataset_stage():
        audit_corpus(args, project, root, dataset)
        path = root / "dataset" / "split_manifest.json"
        if not path.is_file():
            raise StageBlocked("Supply a pair manifest or both SRT directories.")
        return load_corpus(path.parent)

    attempt("source_audit", lambda: source_audit(project, artifacts, dataset))
    corpus = attempt("dataset_audit", dataset_stage)
    if corpus:
        memory = attempt("knowledge", lambda: load_memory(root)[0]
                         if (root / "knowledge" / "current.json").is_file() else build(root, dataset))
    else:
        memory = None
        record("knowledge", "blocked", "A frozen research corpus is required.")
    if memory:
        def embedding_stage():
            status = root / "reports" / "embedding_status.json"
            prior = read_json(status) if status.is_file() else []
            _, samples, _ = load_source(root, "validation", args.limit)
            query_path = root / "benchmark" / "query_set.json"
            query = read_json(query_path) if query_path.is_file() else {}
            reusable = (query.get("dataset_identity") == corpus["identity"] and
                        query.get("sample_ids") == [sample["sample_id"] for sample in samples] and
                        {row["model_id"] for row in prior} == set(MODELS) and
                        all(row["status"] == "retrieval_measured" and
                            row.get("memory_version") == memory["memory_version"] and
                            (root / "vectors" / row["index_version"] / "meta.json").is_file() for row in prior))
            results = prior if reusable else benchmark(
                root, tuple(MODELS), args.limit, True, args.allow_model_download, deadline)
            unavailable = [row["model_id"] for row in results if row["status"] != "retrieval_measured"]
            if unavailable:
                raise StageBlocked(f"Embedding measurements are incomplete for {', '.join(unavailable)}.")
            return results
        attempt("embeddings", embedding_stage)
        ranker_status = root / "reports" / "retrieval_ranker_report.json"
        attempt("retrieval_ranker", lambda: read_json(ranker_status) if ranker_status.is_file()
                else rank(root, args.limit, deadline=deadline))
    else:
        record("embeddings", "blocked", "Knowledge memory is required.")
    comet_ready = not args.skip_comet and cached_comet(project, args)
    record("comet_cache", "complete" if comet_ready else "pending",
           None if comet_ready else "COMET waits for local model weights; translation and contextual evaluation continue.")
    stage_args = Namespace(**{**vars(args), "resume": True, "skip_comet": not comet_ready,
                              "max_runtime": max(1, int(deadline - time.monotonic()))})
    client = attempt("api_verification", lambda: study_client(stage_args))
    phases = ("baseline", "benchmark-embedding-translation", "run-rag", "learn-errors", "run-agentic",
              "optimize", "run-optimized", "final-test")
    if client is None:
        for phase in phases:
            record(phase, "blocked", "The approved endpoint and required model did not pass verification.")
    else:
        attempt("baseline", lambda: baseline(stage_args, project, artifacts, dataset, client))
        for phase in phases[1:]:
            if phase == "run-agentic" and (root / "selection" / "rules.json").exists():
                attempt("rag_with_rules", lambda: remote_stage("run-rag", stage_args, project, root, client))
            attempt(phase, lambda phase=phase: remote_stage(phase, stage_args, project, root, client))
    record("human_review", "pending", "Human preference and post-editing time require reviewers.")
    if (project / "studio/web/out/index.html").is_file():
        record("studio", "available_local", "Dataset, job, review and report controls are available on loopback.")
    else:
        record("studio", "pending", "Build the Studio frontend for local use.")
    if client is not None:
        write_json(root / "last_budget_window.json", {
            "calls_reserved": args.max_api_calls - client.budget.requests_remaining,
            "call_limit": args.max_api_calls,
            "tokens_charged_or_estimated": args.max_tokens - client.budget.tokens_remaining,
            "token_limit": args.max_tokens,
            "elapsed_seconds": round(args.max_runtime - (deadline - time.monotonic()), 3),
        })
    bundle = research_report(artifacts, stages, dataset)
    print(bundle)
    return int(any(state["status"] == "blocked" for state in stages.values()))
