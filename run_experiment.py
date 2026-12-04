import argparse
from contextlib import ExitStack
from pathlib import Path

from dotenv import load_dotenv

from core.config import (EXPERIMENTS, environment_int, experiment_configs, generation_settings,
                         load_prompts, settings_from)
from core.dataset import input_pairs, open_pilot, prepare, split
from core.environment import environment
from core.evaluator import load_gold, run_evaluation
from core.remote_client import RemoteClient, RemoteError, probe_api
from core.report import generate_report, summarize
from core.storage import read_json, workspace_lock, write_json
from core.translator import run_translation
from research_pipeline.cli import COMMANDS as RESEARCH_COMMANDS, add_commands, execute as execute_research

PROJECT = Path(__file__).resolve().parent
ENV_PATH = PROJECT / ".nenv" / ".env"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def parser():
    shared = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    shared.add_argument("--artifacts-dir", type=Path, help="Root for reports, experiment results and default dataset")
    shared.add_argument("--dataset-dir", type=Path)
    shared.add_argument("--settings", type=Path)
    shared.add_argument("--experiment-config", type=Path)
    shared.add_argument("--prompts-dir", type=Path)
    shared.add_argument("--env-file", type=Path)
    main = argparse.ArgumentParser(description="DramaRAG Phase 1 experiments", parents=[shared])
    commands = main.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", parents=[shared])
    prep.add_argument("--manifest", type=Path)
    prep.add_argument("--chinese-dir", type=Path)
    prep.add_argument("--gold-dir", type=Path)
    sample = commands.add_parser("split", parents=[shared])
    sample.add_argument("--seed", type=int)
    sample.add_argument("--pilot-size", type=positive_int)
    commands.add_parser("environment", parents=[shared])
    commands.add_parser("report", parents=[shared])
    add_commands(commands, shared, positive_int)
    for name in ("test-api", "run", "evaluate", "analyze"):
        command = commands.add_parser(name, parents=[shared])
        command.add_argument("--request-budget", type=positive_int)
        command.add_argument("--token-budget", type=positive_int)
        if name != "test-api":
            command.add_argument("--experiments", nargs="+", choices=("all", *EXPERIMENTS), default=["all"])
        if name == "run":
            command.add_argument("--limit", type=positive_int)
            command.add_argument("--resume", action="store_true")
        if name == "evaluate":
            command.add_argument("--skip-judge", action="store_true", help="Run local automatic evaluation only")
            command.add_argument("--skip-comet", action="store_true")
    return main


def selected(names, configs):
    if "all" in names:
        if names != ["all"]:
            raise ValueError("Use 'all' by itself or list individual experiment IDs.")
        return {key: configs[key] for key in EXPERIMENTS}
    return {key: configs[key] for key in names}


def api(args):
    return RemoteClient.from_env(args.request_budget, args.token_budget)


def execute(args, artifacts, dataset):
    load_dotenv(dotenv_path=getattr(args, "env_file", ENV_PATH), override=False,
                encoding="utf-8-sig", interpolate=False)
    reports = artifacts / "reports"
    root = artifacts / "experiments"
    cmd = args.command
    if cmd in RESEARCH_COMMANDS:
        return execute_research(args, PROJECT, artifacts, dataset)
    if cmd == "environment":
        write_json(reports / "environment_report.json", environment())
        print(reports / "environment_report.json")
        return 0
    settings = settings_from(getattr(args, "settings", PROJECT / "configs/settings.json"))
    if cmd == "prepare":
        if args.manifest and (args.chinese_dir or args.gold_dir):
            raise ValueError("Choose --manifest or the paired input directories.")
        if (dataset / "splits/pilot_manifest.json").exists():
            raise ValueError("Dataset contains a frozen pilot. Use a new --dataset-dir to prepare other data.")
        pairs = input_pairs(args.manifest, args.chinese_dir or dataset / "chinese",
                            args.gold_dir or dataset / "thai_gold")
        stats = prepare(dataset, reports, pairs, settings["alignment_overlap"])
        print(f"{stats['episode_count']} episode(s), {stats['eligible_1_to_1']} eligible 1:1 pairs")
        return 0
    if cmd == "split":
        seed = args.seed if args.seed is not None else environment_int("RANDOM_SEED", 42)
        size = args.pilot_size if args.pilot_size is not None else environment_int("PILOT_SIZE", 200, 1)
        manifest = split(dataset, reports, seed, size)
        print(f"Frozen pilot: {manifest['actual']}/{manifest['requested']} validation pairs ({manifest['grouping']})")
        return 0
    if cmd == "test-api":
        try:
            result = probe_api(api(args), generation_settings(settings))
        except ValueError as exc:
            result = {"chat": None, "status": "unavailable", "reason": str(exc)}
        write_json(reports / "api_probe.json", result)
        print(f"API probe: {result.get('chat') or result.get('reason') or result.get('listing')}")
        generation = generation_settings(settings)
        supported = ((generation["temperature"] is None or result.get("temperature") == "accepted")
                     and (generation["seed"] is None or result.get("seed") == "accepted")
                     and (not generation["structured"] or result.get("structured_json") == "ok"))
        return 0 if result["chat"] == "ok" and supported else 1
    if cmd == "report":
        write_json(reports / "environment_report.json", environment())
        print(generate_report(root, dataset, reports, PROJECT, settings["evaluation_context"]))
        return 0
    manifest, pilot, chinese = open_pilot(dataset)
    experiments = selected(args.experiments, experiment_configs(
        getattr(args, "experiment_config", PROJECT / "configs/experiments.json")))
    prompts = load_prompts(getattr(args, "prompts_dir", PROJECT / "prompts"))
    if cmd == "run":
        client = api(args)
        done = run_translation(root, manifest, pilot, chinese, experiments, prompts, settings,
                               client, args.limit, args.resume)
        return 0 if done else 1
    thai, index = load_gold(dataset, manifest)
    client = None if getattr(args, "skip_judge", False) else api(args)
    done = run_evaluation(root, manifest, pilot, chinese, thai, index, experiments, prompts, settings,
                          client, "judge" if cmd == "evaluate" else "errors",
                          cmd == "evaluate" and not args.skip_comet)
    if cmd == "evaluate":
        summarize(root, dataset, tuple(experiments))
    return 0 if done else 1


def main():
    args = parser().parse_args()
    artifacts = getattr(args, "artifacts_dir", PROJECT)
    dataset = getattr(args, "dataset_dir", artifacts / "dataset")
    try:
        with ExitStack() as stack:
            # A custom dataset can also be shared by distinct output roots.
            for path in sorted({artifacts.resolve(), dataset.resolve()}):
                stack.enter_context(workspace_lock(path))
            return execute(args, artifacts, dataset)
    except KeyboardInterrupt:
        print("Stopped. Committed results can be resumed.")
        return 130
    except (ValueError, OSError, KeyError, TypeError, RemoteError) as exc:
        print(f"DramaRAG: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
