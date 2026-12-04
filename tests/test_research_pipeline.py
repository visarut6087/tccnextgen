import importlib.util
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from core.config import EXPERIMENTS, load_prompts
from core.dataset import episode_key
from core.remote_client import Budget, RemoteClient
from core.storage import read_json
from research_pipeline.corpus import duplicates, freeze_corpus, load_corpus
from research_pipeline.evaluation import evaluate, paired_statistics
from research_pipeline.inference import action_validator, translate_sample
from research_pipeline.learning import parameter_trials, rule_candidate
from research_pipeline.memory import build, load, tokens
from research_pipeline.reporting import research_report
from research_pipeline.retrieval import LexicalIndex, Model, dense_search, metrics, vector_store
from research_pipeline.study import StageBlocked, run_variant, study_client

PROJECT = Path(__file__).resolve().parents[1]


def write_srt(path, lines, newline="\n", encoding="utf-8"):
    text = "\n\n".join(f"{i + 1}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\n{line}"
                       for i, line in enumerate(lines))
    path.write_bytes(text.replace("\n", newline).encode(encoding))


class CorpusTests(unittest.TestCase):
    def test_canonical_duplicates_and_freeze_blocks_changed_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            left, right = root / "left.srt", root / "right.srt"
            alias, alias_gold = root / "alias.srt", root / "alias-gold.srt"
            write_srt(left, ["你去嗎", "谢谢", "对不起", "等一下"])
            write_srt(alias, ["你去嗎", "谢谢", "对不起", "等一下"], "\r\n", "utf-8-sig")
            write_srt(right, ["หนึ่ง", "สอง", "สาม", "สี่"])
            write_srt(alias_gold, ["หนึ่ง", "สอง", "สาม", "สี่"], "\r\n", "utf-8-sig")
            pairs, report = duplicates([("x", "a", left, right), ("x", "b", alias, alias_gold)])
            self.assertEqual(len(pairs), 1)
            self.assertEqual(report["groups"][0]["episodes"], [["x", "a"], ["x", "b"]])
            manifest = freeze_corpus(root / "dataset", root / "reports", pairs, .75, 42)
            self.assertEqual(manifest["grouping"], "scene")
            self.assertEqual(sum(manifest["counts"].values()), 4)
            self.assertEqual(manifest, load_corpus(root / "dataset"))
            with self.assertRaisesRegex(ValueError, "frozen"):
                freeze_corpus(root / "dataset", root / "reports", pairs, .75, 31)
            (root / "dataset/splits/test.jsonl").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity"):
                load_corpus(root / "dataset")

    def test_knowledge_contains_only_knowledge_gold_and_omits_shared_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            pairs = []
            for i, prefix in enumerate(("找", "问", "赶", "说")):
                chinese, thai = root / f"{i}.srt", root / f"gold-{i}.srt"
                write_srt(chinese, ["不可收录的重复句", f"{prefix}钥匙", f"{prefix}书本"])
                write_srt(thai, [f"ซ้ำ {i}", f"กุญแจ {i}", f"หนังสือ {i}"])
                pairs.append(("series", str(i), chinese, thai))
            freeze_corpus(root / "dataset", root / "reports", pairs, .75, 42)
            result = build(root, root / "legacy")
            status, records, _ = load(root)
            self.assertEqual(result, status)
            self.assertEqual(len(records), 2)
            self.assertEqual(result["excluded"]["held_out_source"], 1)
            self.assertTrue(all(row["split"] == "knowledge" for row in records))
            self.assertTrue(all("不可收录" not in json.dumps(row, ensure_ascii=False) for row in records))
            self.assertEqual(len({row["episode_id"] for row in records}), 1)


class RetrievalTests(unittest.TestCase):
    def test_lexical_and_relevance_metrics(self):
        records = [{"record_id": "a", "source": "请帮我找钥匙"},
                   {"record_id": "b", "source": "狗去了森林"}]
        index = LexicalIndex(records)
        self.assertIn("钥匙", tokens("找钥匙"))
        self.assertEqual(index.search("帮我找钥匙", 2)[0], "a")
        labels = index.proxy_relevance("帮我找钥匙")
        self.assertEqual(metrics(["b", "a"], labels)["recall_at_1"], 0)
        self.assertEqual(metrics(["a"], labels)["mrr_at_10"], 1)
        self.assertIsNone(metrics(["a"], {}))

    @unittest.skipUnless(importlib.util.find_spec("qdrant_client"), "optional qdrant-client dependency")
    def test_named_vector_index_reuses_existing_points_and_filters_metadata(self):
        class TestEmbedder:
            model = Model("test", "in-memory", "test only")
            revision = "mock"

            def __init__(self):
                self.calls = 0

            def encode(self, items):
                self.calls += 1
                return [[1.0, 0.0] if "找" in item else [0.0, 1.0] for item in items]

        records = [{"record_id": "a", "source": "找钥匙", "previous_zh": [], "next_zh": [],
                    "episode_id": "1", "series_id": "same"},
                   {"record_id": "b", "source": "无关", "previous_zh": [], "next_zh": [],
                    "episode_id": "2", "series_id": "different"}]
        with tempfile.TemporaryDirectory() as folder:
            embedder = TestEmbedder()
            with vector_store(Path(folder), "memory", "mock", embedder, records) as (store, identity, _):
                self.assertEqual(list(dense_search(store, "sentence", [1, 0], 2, series="same")), ["a"])
            calls = embedder.calls
            with vector_store(Path(folder), "memory", "mock", embedder, records) as (store, second, _):
                self.assertEqual(identity, second)
                self.assertEqual(embedder.calls, calls)
                self.assertEqual(store.count("memory").count, 2)


class AgentTests(unittest.TestCase):
    def test_preflight_confirms_configured_model_on_chat_when_unlisted(self):
        url = "https://test.invalid/api/v1/chat/completions"
        model = "configured-test-model"
        key = "test-bearer"
        args = Namespace(max_api_calls=2, max_tokens=1000, max_runtime=10)
        with patch.dict(os.environ, {"OLLAMA_URL": url, "OLLAMA_MODEL": model, "OLLAMA_API_KEY": key,
                                     "API_PROTOCOL": "auto"}):
            for served_model in (model, "different-model"):
                endpoints = []

                def transport(endpoint, payload):
                    endpoints.append(endpoint)
                    if payload is None:
                        return {"data": [{"id": "another-listed-model"}]}
                    self.assertEqual(payload["model"], model)
                    return {"model": served_model, "choices": [{"message": {"content": '{"ok":true}'}}]}

                client = RemoteClient(url, model, key, retries=0, transport=transport)
                with patch.object(RemoteClient, "from_env", return_value=client):
                    if served_model == model:
                        self.assertIs(study_client(args), client)
                    else:
                        with self.assertRaisesRegex(StageBlocked, "OLLAMA_MODEL"):
                            study_client(args)
                self.assertEqual(endpoints, ["https://test.invalid/api/v1/models", url])

    def test_dynamic_routing_critic_can_request_revision_without_gold(self):
        outcomes = iter([{"sample_id": "x", "translation": "ร่างแรก"},
                         {"action": "review"}, {"action": "translate", "feedback": "Check tone"},
                         {"action": "translate"}, {"sample_id": "x", "translation": "ฉบับแก้ไข"},
                         {"action": "accept"}])
        requests = []
        def transport(url, payload):
            requests.append(json.loads(payload["messages"][1]["content"]))
            return {"choices": [{"message": {"content": json.dumps(next(outcomes))}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        client = RemoteClient("https://test.invalid/v1/chat/completions", "mock", retries=0, transport=transport)
        sample = {"sample_id": "x", "series_id": "s", "episode_id": "e", "scope": [0, 1], "zh_index": 0,
                  "thai_gold": "HIDDEN TEST REFERENCE"}
        episodes = {episode_key(sample): [{"cue_id": 1, "start_time": 0, "end_time": 500,
                                          "original_text": "听着"}]}
        recipe = {"baseline": dict(zip(("previous", "next", "emotion", "adaptive"), EXPERIMENTS["B0"])),
                  "channels": [], "agent_level": 4}
        prompts = load_prompts(PROJECT / "prompts")
        settings = read_json(PROJECT / "configs/settings.json")
        # First routing decision can only choose translation, context analysis, or expansion.
        outcomes = iter([{"action": "translate"}, *list(outcomes)])
        row, fatal = translate_sample(client, sample, episodes, recipe, prompts, settings)
        self.assertFalse(fatal)
        self.assertEqual(row["prediction_th"], "ฉบับแก้ไข")
        self.assertEqual(row["revision_count"], 1)
        self.assertEqual(row["termination_reason"], "accept")
        self.assertNotIn("HIDDEN TEST REFERENCE", json.dumps(requests))
        with self.assertRaises(ValueError):
            action_validator(["accept"])({"action": "execute"})

    def test_paired_statistics_and_bounded_candidates(self):
        stats = paired_statistics({"a": 1, "b": 2}, {"a": 0, "b": 2, "c": 7},
                                  {"a": "episode", "b": "episode"}, 42, 50)
        self.assertEqual((stats["wins"], stats["ties"], stats["losses"]), (1, 1, 0))
        self.assertEqual(stats["bootstrap"], "cue_exploratory")
        self.assertEqual(parameter_trials({}, 42, 4), parameter_trials({}, 42, 4))
        with self.assertRaises(ValueError):
            rule_candidate({"pattern": "谢谢", "strategy": "Match tone"}, "找钥匙", "dev")

    def test_variant_resume_and_mock_evaluation_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            def transport(url, payload):
                data = json.loads(payload["messages"][1]["content"])
                result = json.dumps({"sample_id": data["sample_id"], "translation": "ภาษาไทย"})
                self.assertNotIn("HIDDEN", payload["messages"][1]["content"])
                return {"choices": [{"message": {"content": result}}]}
            def client(calls):
                return RemoteClient("https://test.invalid/v1/chat/completions", "mock",
                                    retries=0, budget=Budget(calls), transport=transport)
            samples = [{"sample_id": str(i), "series_id": "s", "episode_id": "e", "scope": [0, 3],
                        "split": "validation", "zh_index": i} for i in range(3)]
            chinese = {("s", "e"): [{"cue_id": i, "start_time": 500 * i, "end_time": 500 * i + 450,
                                      "original_text": "找钥匙"} for i in range(3)]}
            thai = {("s", "e"): [{**cue, "original_text": "HIDDEN"} for cue in chinese[("s", "e")]]}
            refs = {str(i): i for i in range(3)}
            recipe = {"baseline": dict(zip(("previous", "next", "emotion", "adaptive"), EXPERIMENTS["B0"])),
                      "channels": []}
            audience = {"dataset_hash": "fake-test-fixture", "identity": "integration-fixture", "seed": 42}
            prompts = load_prompts(PROJECT / "prompts")
            settings = read_json(PROJECT / "configs/settings.json")
            def run(api, resume):
                run_variant(root / "runs", "R0", audience, samples, chinese, recipe, prompts, settings,
                            api, {}, None, [], PROJECT, resume, provenance="mock")
            with self.assertRaises(StageBlocked):
                run(client(1), False)
            run(client(2), True)
            def report(provenance):
                return evaluate(root / "runs", root / "reports", "rag", audience, samples, chinese, thai,
                                refs, ("R0",), prompts, settings, provenance=provenance)
            with self.assertRaisesRegex(ValueError, "provenance"):
                report("real")
            self.assertIsNone(report("mock"))
            result = read_json(root / "reports/rag_summary.json")[0]
            self.assertEqual(result["successful_samples"], 3)
            self.assertEqual(result["provenance"], "mock")
            run_variant(root / "runs", "R1", audience, samples, chinese, recipe, prompts, settings,
                        client(0), {}, None, [], PROJECT, True, provenance="mock")
            from core.storage import read_rows
            reused = read_rows(root / "runs/R1/predictions.jsonl")
            self.assertEqual(len(reused), 3)
            self.assertTrue(all(row["reused_from"]["experiment_id"] == "R0" for row in reused))


class ReportTests(unittest.TestCase):
    def test_report_bundle_excludes_inputs_and_guards_configured_credentials(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reports = root / "reports"
            reports.mkdir()
            (root / "private.env").write_text("temporary-test-credential", encoding="utf-8")
            with patch.dict(os.environ, {"OLLAMA_API_KEY": "temporary-test-credential"}):
                result = research_report(root, {"baseline": {"status": "blocked"}})
                with ZipFile(result) as bundle:
                    self.assertFalse(any(name.endswith((".env", ".srt")) for name in bundle.namelist()))
                    manifest = json.loads(bundle.read("reports/reproducibility_manifest.json"))
                    self.assertEqual(manifest["stages"]["baseline"]["status"], "blocked")
                (reports / "source_audit.md").write_text("temporary-test-credential", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "credential material"):
                    research_report(root, {})


if __name__ == "__main__":
    unittest.main()
