import sys
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path

from dotenv import load_dotenv

from core.config import experiment_configs
from core.srt_parser import parse_srt
from core.storage import Journal, digest, file_hash, workspace_lock
from research_pipeline.inference import translate_sample
from research_pipeline.study import (open_retriever, read_selection, rule_set,
                                     settings_and_prompts, study_client, StageBlocked)
from run_experiment import ENV_PATH, PROJECT


def translate_episode(root, source_id, configuration, calls, tokens, seconds):
    load_dotenv(ENV_PATH, override=False, encoding="utf-8-sig", interpolate=False)
    research = PROJECT / "research"
    source = root / "uploads" / f"{source_id}.srt"
    cues, _ = parse_srt(source, "studio", source_id)
    if not cues:
        raise ValueError("The upload has no valid cues.")
    args = Namespace(max_api_calls=calls, max_tokens=tokens, max_runtime=seconds)
    client = study_client(args)
    settings, prompts = settings_and_prompts(args, PROJECT)
    with ExitStack() as stack:
        stack.enter_context(workspace_lock(PROJECT))
        retriever = None
        vectors = {}
        if configuration == "validated":
            selection = read_selection(research, "optimization")
            recipe = selection["recipe"]
            if selection["model"] != client.model:
                raise ValueError("The selected recipe was validated with a different model.")
            if set(recipe["channels"]) - {"rules"}:
                retriever, vectors = stack.enter_context(open_retriever(research, selection["embedding_model"]))
                if vectors["index_version"] != selection["index_version"]:
                    raise ValueError("The validated retrieval index has changed.")
        else:
            design = experiment_configs(PROJECT / "configs/experiments.json")[configuration]
            recipe = {"baseline": design, "channels": []}
        rules = rule_set(research) if "rules" in recipe["channels"] else []
        identity = digest({"source": file_hash(source), "recipe": recipe, "vectors": vectors, "rules": rules,
                           "model": client.model, "endpoint_hash": digest(client.url),
                           "prompts": prompts, "settings": settings})
        folder = root / "translations" / source_id / configuration
        journal = Journal(folder / "predictions.jsonl", identity, configuration, True)
        for index, cue in enumerate(cues):
            sample_id = str(cue["position"])
            if journal.latest.get(sample_id, {}).get("status") == "success":
                continue
            sample = {"sample_id": sample_id, "series_id": "studio", "episode_id": source_id,
                      "scope": [0, len(cues)], "zh_index": index}
            record, fatal = translate_sample(client, sample, {("studio", source_id): cues},
                                             recipe, prompts, settings, retriever, rules)
            journal.append(record)
            if fatal:
                raise StageBlocked(record["error_message"])
        complete = sum(row["status"] == "success" for row in journal.latest.values())
    print(f"Episode translation {complete}/{len(cues)}")
    return int(complete < len(cues))


if __name__ == "__main__":
    try:
        folder, episode, configuration, calls, tokens, seconds = sys.argv[1:]
        raise SystemExit(translate_episode(Path(folder), episode, configuration, int(calls), int(tokens), int(seconds)))
    except (StageBlocked, ValueError, OSError) as exc:
        print(str(exc))
        raise SystemExit(1) from None
