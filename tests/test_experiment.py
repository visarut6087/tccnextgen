import json
import os
import secrets
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from dotenv import load_dotenv

from core.alignment import align
from core.config import experiment_configs, generation_settings, load_prompts, settings_from
from core.context_builder import chinese_context, evaluation_context
from core.dataset import input_pairs, open_pilot, prepare, split
from core.emotion_analyzer import FIELDS
from core.evaluator import SCORES, judge_scores, load_gold, run_evaluation
from core.metrics import corpus_scores, per_sample
from core.remote_client import Budget, BudgetExceeded, RemoteClient, RemoteError, Usage, probe_api
from core.report import generate_report, summarize
from core.srt_parser import parse_srt
from core.storage import Journal, read_json, read_rows
from core.translator import adaptive_context, run_translation

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = settings_from(ROOT / "configs/settings.json")
GENERATION = generation_settings(SETTINGS)
CONFIGS = experiment_configs(ROOT / "configs/experiments.json")
PROMPTS = load_prompts(ROOT / "prompts")


def cue(cue_id, start, end, text="场景"):
    return {"cue_id": cue_id, "start_time": start, "end_time": end, "duration": end - start,
            "original_text": text, "duplicate_id": False}


def srt(prefix, count=100):
    return "\n\n".join(f"{i + 1}\n00:00:{i // 2:02d},{i % 2 * 500:03d} --> "
                       f"00:00:{i // 2:02d},{i % 2 * 500 + 400:03d}\n{prefix}{i}"
                       for i in range(count))


def reply(value):
    return {"choices": [{"message": {"content": json.dumps(value)}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


class MockQwen:
    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, endpoint, request):
        if endpoint.endswith("/v1/models"):
            return {"data": [{"id": "mock-qwen"}]}
        system, user = request["messages"]
        prompt = system["content"]
        payload = json.loads(user["content"])
        with self.lock:
            self.calls.append((prompt, payload))
        if prompt == PROMPTS["adaptive_context"]:
            return reply({"direction": "both" if "both" in payload["available_directions"] else "none",
                          "reason": "mock decision", "confidence": 0.6})
        if prompt == PROMPTS["emotion_analysis"]:
            return reply({**dict.fromkeys(FIELDS), "confidence": 0.5,
                          "supporting_cue_ids": [payload["target_zh"]["cue_id"]]})
        if prompt == PROMPTS["evaluation"]:
            return reply({**dict.fromkeys(SCORES, 4), "pronoun_score": None})
        if prompt == PROMPTS["error_analysis"]:
            return reply({"error_types": ["Valid Alternative Translation"], "supporting_evidence": ["fixture"],
                          "error_explanation": "fixture", "suggested_translation": None,
                          "suggested_general_rule": "fixture", "confidence": 0.5})
        if prompt == PROMPTS["translation"]:
            return reply({"sample_id": payload["sample_id"], "translation": "บทสนทนา"})
        return reply({"ok": True})

    def client(self, concurrency=1, budget=None, key=""):
        return RemoteClient("http://test.invalid/v1/chat/completions", "mock-qwen", key, retries=0,
                            concurrency=concurrency, transport=self, budget=budget)


class SubtitleTests(unittest.TestCase):
    def test_utf8_bom_multiline_empty_invalid_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "test.srt"
            file.write_text("1\n00:00:00,000 --> 00:00:01,000\n中\n文\n\n"
                            "1\n00:00:01,000 --> 00:00:02,000\n\n"
                            "3\n00:61:00,000 --> 00:61:01,000\n零", encoding="utf-8-sig")
            cues, issues = parse_srt(file, "series", "episode")
        self.assertEqual([row["original_text"] for row in cues], ["中\n文", ""])
        self.assertEqual(cues[0]["duration"], 1000)
        self.assertTrue(all(row["duplicate_id"] for row in cues))
        self.assertCountEqual([row["reason"] for row in issues],
                              ["empty_cue", "invalid_timestamp", "duplicate_cue_id", "duplicate_cue_id"])

    def test_alignment_uses_intervals_and_keeps_group_ids(self):
        zh = [cue(8, 0, 1000), cue(9, 2000, 3000), cue(10, 3100, 4000), cue(11, 4200, 5000),
              cue(12, 6000, 6800), cue(13, 6800, 7600), cue(14, 9000, 10000)]
        th = [cue(20, 0, 1000), cue(21, 2000, 2500), cue(22, 2500, 3000),
              cue(23, 3100, 5000), cue(24, 6000, 7300), cue(25, 6500, 7600), cue(14, 10100, 11000)]
        got = list(align(zh, th, 0.75))
        self.assertEqual([r["shape"] for r in got], ["1:1", "1:2", "2:1", "2:2", "1:0", "0:1"])
        self.assertEqual(got[3]["zh_cue_ids"], [12, 13])
        self.assertEqual(got[3]["th_cue_ids"], [24, 25])
        self.assertIsNone(got[3]["review_reason"])
        self.assertTrue(all(row["review_reason"] for row in got[-2:]))

    def test_low_overlap_relegated_to_review(self):
        self.assertEqual(list(align([cue(1, 0, 1000)], [cue(1, 0, 600)], 0.75))[0]["review_reason"],
                         "ambiguous_overlap")

    def test_unpaired_stem_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "zh", root / "th"
            a.mkdir()
            b.mkdir()
            (a / "one.srt").touch()
            (b / "two.srt").touch()
            with self.assertRaisesRegex(ValueError, "Unpaired stems"):
                input_pairs(None, a, b)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "dataset"
        self.reports = self.root / "reports"
        self.experiments = self.root / "experiments"
        zh, th = self.root / "chinese.srt", self.root / "thai.srt"
        zh.write_text(srt("场景"), encoding="utf-8")
        th.write_text(srt("เฉลย"), encoding="utf-8")
        prepare(self.dataset, self.reports, [("s", "e", zh, th)], 0.75)
        self.manifest = split(self.dataset, self.reports, 42, 20)
        _, self.pilot, self.chinese = open_pilot(self.dataset)

    def test_sampling_reproducibility_and_split_disjointness(self):
        self.assertEqual(self.manifest, split(self.dataset, self.reports, 42, 20))
        self.assertEqual(len(self.pilot), 20)
        ids = []
        for name in ("knowledge", "development", "validation", "test"):
            ids.extend(row["sample_id"] for row in read_rows(self.dataset / f"splits/{name}.jsonl"))
        self.assertEqual(len(ids), len(set(ids)))
        with self.assertRaisesRegex(ValueError, "different pilot"):
            split(self.dataset, self.reports, 123, 20)

    def test_context_uses_original_episode_not_sample_order(self):
        sample = {"series_id": "s", "episode_id": "e", "sample_id": "one", "zh_index": 7, "scope": [6, 9]}
        before, target, after = chinese_context(sample, self.chinese, 10, 10)
        self.assertEqual([row["cue_id"] for row in before], [7])
        self.assertEqual(target["cue_id"], 8)
        self.assertEqual([row["cue_id"] for row in after], [9])
        thai, index = load_gold(self.dataset, self.manifest)
        row = self.pilot[0]
        review = evaluation_context(row, self.chinese, thai, index, 5, "บทสนทนา")
        self.assertEqual(review["thai_gold_target"], f"เฉลย{row['zh_index']}")
        self.assertEqual(review["chinese_target"], f"场景{row['zh_index']}")

    def test_adaptive_expansion_and_context_token_limits(self):
        mock = MockQwen()
        sample = {"series_id": "s", "episode_id": "e", "sample_id": "one", "zh_index": 40, "scope": [0, 100]}
        usage = Usage()
        _, info = adaptive_context(mock.client(), PROMPTS["adaptive_context"], sample, self.chinese,
                                   {**SETTINGS, "adaptive_max_context_tokens": 10000}, usage)
        self.assertEqual(len(info["expansion_steps"]), 3)
        self.assertEqual(len(info["final_previous_context"]), 10)
        self.assertEqual(info["api_calls"], 4)
        _, capped = adaptive_context(mock.client(), PROMPTS["adaptive_context"], sample, self.chinese,
                                     {**SETTINGS, "adaptive_max_context_tokens": 1}, Usage())
        self.assertEqual(capped["context_token_upper_estimate"], 0)
        self.assertEqual(capped["expansion_steps"], [])

    def run_mock(self, mock, limit, resume=False, configs=CONFIGS, budget=None, key=""):
        return run_translation(self.experiments, self.manifest, self.pilot, self.chinese, configs,
                               PROMPTS, SETTINGS, mock.client(concurrency=2, budget=budget, key=key), limit, resume)

    def test_smoke_B0_through_B6_and_no_gold_leakage(self):
        mock = MockQwen()
        gold_path = self.dataset / "aligned/episode_gold.jsonl"
        gold_path.rename(gold_path.with_suffix(".offline"))
        self.assertTrue(self.run_mock(mock, 5))
        expected = self.manifest["sample_ids"][:5]
        for experiment, config in CONFIGS.items():
            rows = read_rows(self.experiments / experiment / "predictions.jsonl")
            self.assertCountEqual([row["sample_id"] for row in rows], expected)
            self.assertTrue(all(row["status"] == "success" for row in rows))
            self.assertTrue(all(bool(row["emotion_analysis"]) == config["emotion"] for row in rows))
            if experiment == "B0":
                self.assertTrue(all(not row["previous_zh"] and not row["next_zh"] for row in rows))
        for prompt, payload in mock.calls:
            self.assertNotIn("เฉลย", json.dumps(payload, ensure_ascii=False))
            self.assertFalse(any("gold" in key for key in payload))

    def test_budget_resume_retries_only_unfinished_samples(self):
        first = MockQwen()
        b0 = {"B0": CONFIGS["B0"]}
        self.assertFalse(self.run_mock(first, 5, configs=b0, budget=Budget(requests=2)))
        path = self.experiments / "B0"
        checkpoint = read_json(path / "checkpoint.json")
        self.assertEqual(len(checkpoint["successful_ids"]), 2)
        mock = MockQwen()
        self.assertTrue(self.run_mock(mock, 5, True, b0))
        self.assertEqual(len(mock.calls), 3)
        self.assertEqual(len(read_json(path / "checkpoint.json")["successful_ids"]), 5)

    def test_missing_evaluation_results_remain_unavailable(self):
        mock = MockQwen()
        self.run_mock(mock, 3, configs={"B0": CONFIGS["B0"]})
        summary = summarize(self.experiments, self.dataset)["summaries"]
        self.assertEqual(summary[0]["coverage"], 1)
        self.assertEqual(summary[0]["common_evaluated_samples"], 0)
        self.assertIsNone(summary[0]["chrf_score"])
        self.assertIsNone(summary[0]["naturalness_score"])

    def test_evaluation_error_analysis_and_report_bundle(self):
        mock = MockQwen()
        challenge = secrets.token_urlsafe(24)
        self.run_mock(mock, 2, key=challenge)
        thai, index = load_gold(self.dataset, self.manifest)
        for stage in ("judge", "errors"):
            self.assertTrue(run_evaluation(self.experiments, self.manifest, self.pilot, self.chinese, thai,
                                           index, CONFIGS, PROMPTS, SETTINGS, mock.client(key=challenge), stage, False))
        for prompt, payload in mock.calls:
            if prompt in (PROMPTS["evaluation"], PROMPTS["error_analysis"]):
                self.assertNotIn("experiment_id", payload)
                self.assertNotIn("sample_id", payload)
                self.assertIn("thai_gold_target", payload)
        bundle = generate_report(self.experiments, self.dataset, self.reports, ROOT, 5)
        with ZipFile(bundle) as report:
            names = report.namelist()
            self.assertFalse(any(Path(name).name == ".env" or challenge.encode() in report.read(name)
                                 for name in names))
        self.assertIn("reports/experiment_summary.csv", names)
        self.assertIn("reports/charts/chrf_score.png", names)
        self.assertNotIn("reports/charts/comet_score.png", names)
        self.assertFalse(any(name.endswith(".srt") for name in names))
        metrics = read_json(self.experiments / "B6/metrics.json")
        self.assertEqual(metrics["common_evaluated_samples"], 2)
        self.assertEqual(metrics["naturalness_score"], 4)
        self.assertIsNone(metrics["pronoun_score"])
        self.assertIsNone(metrics["comet_score"])
        self.assertEqual(read_json(self.reports / "best_baseline_config.json")["status"], "unavailable")
        self.assertTrue(all(x["status"] == "pending_validation"
                            for x in read_rows(self.reports / "suggested_rules.jsonl")))


class ApiAndStorageTests(unittest.TestCase):
    def test_experiment_configuration_matches_design(self):
        self.assertEqual(list(CONFIGS), [f"B{i}" for i in range(7)])
        self.assertEqual((CONFIGS["B4"]["previous"], CONFIGS["B4"]["next"]), (5, 5))
        self.assertTrue(CONFIGS["B5"]["emotion"])
        self.assertTrue(CONFIGS["B6"]["adaptive"])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "config.json"
            file.write_text(json.dumps({**CONFIGS, "B4": CONFIGS["B3"]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "B4"):
                experiment_configs(file)

    def test_http_adapters_model_lists_payloads_and_usage(self):
        requests = []
        challenge = secrets.token_urlsafe(24)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def send_json(self, data):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

            def do_GET(self):
                if self.path == "/v1/models":
                    self.send_json({"data": [{"id": "mock"}]})
                else:
                    self.send_json({"models": [{"name": "mock"}]})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, payload, self.headers.get("Authorization")))
                if self.path.startswith("/api/chat"):
                    self.send_json({"message": {"content": '{"ok": true}'}, "prompt_eval_count": 3,
                                    "eval_count": 2})
                else:
                    self.send_json(reply({"ok": True}))

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                root = f"http://127.0.0.1:{server.server_port}"
                for path, expected, key in (("/v1/chat/completions", (10, 5), ""),
                                            ("/api/chat?parameter=value", (3, 2), challenge)):
                    client = RemoteClient(root + path, "mock", key, retries=0)
                    self.assertEqual(client.models(), ["mock"])
                    usage = Usage()
                    self.assertTrue(client.chat("probe", {}, GENERATION, lambda row: row["ok"], usage))
                    self.assertEqual((usage.prompt_tokens, usage.completion_tokens), expected)
            finally:
                server.shutdown()
                thread.join()
        compat, native = requests
        self.assertEqual((compat[0], native[0]), ("/v1/chat/completions", "/api/chat?parameter=value"))
        self.assertIsNone(compat[2])
        self.assertTrue(native[2] == "Bearer " + challenge)
        self.assertIn("response_format", compat[1])
        self.assertNotIn("options", compat[1])
        self.assertEqual(native[1]["options"]["num_predict"], GENERATION["max_tokens"])
        self.assertEqual(native[1]["format"], "json")
        self.assertNotIn("response_format", native[1])

    def test_dotenv_and_runtime_controls(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"API_TIMEOUT": "7"}, clear=True):
            path = Path(temp) / ".env"
            path.write_text("OLLAMA_URL=https://test.invalid/prefix/v1/chat/completions\n"
                            "OLLAMA_MODEL=mock\nAPI_TIMEOUT=120\nTEMPERATURE=\n"
                            "RANDOM_SEED=97\nEVAL_DEVICE=cpu\nEVAL_BATCH_SIZE=3\n", encoding="utf-8")
            load_dotenv(path, override=False)
            client = RemoteClient.from_env()
            settings = settings_from(ROOT / "configs/settings.json")
            self.assertEqual(client.url, "https://test.invalid/prefix/v1/chat/completions")
            self.assertEqual(client.models_url, "https://test.invalid/prefix/v1/models")
            self.assertEqual(client.timeout, 7)
            self.assertEqual(client.key, "")
            self.assertIsNone(settings["temperature"])
            self.assertEqual((settings["seed"], settings["eval_device"], settings["comet_batch_size"]),
                             (97, "cpu", 3))
        with self.assertRaisesRegex(ValueError, "must end in"):
            RemoteClient("https://test.invalid/v1", "mock")

    def test_credential_echo_never_becomes_a_prediction(self):
        challenge = secrets.token_urlsafe(24)
        def echo(_, __):
            return reply({"echo": [challenge]})
        client = RemoteClient("https://test.invalid/v1/chat/completions", "mock", challenge, transport=echo)
        with self.assertRaisesRegex(RemoteError, "^API response contained credential material$"):
            client.chat("probe", {}, GENERATION, lambda row: row, Usage())

    def test_invalid_api_response_retries_with_backoff(self):
        responses = iter([RemoteError("HTTP 429", retryable=True, http_status=429),
                          {"choices": [{"message": {"content": "broken JSON"}}]}, reply({"ok": True})])
        delay = []
        def transport(_, __):
            row = next(responses)
            if isinstance(row, Exception):
                raise row
            return row
        client = RemoteClient("http://test.invalid/v1/chat/completions", "mock",
                              transport=transport, sleep=delay.append)
        usage = Usage()
        self.assertTrue(client.chat("probe", {}, GENERATION, lambda row: row["ok"], usage))
        self.assertEqual(delay, [1, 2])
        self.assertEqual((usage.total_api_calls, usage.retry_count, usage.prompt_tokens), (3, 2, 10))

    def test_authentication_and_token_budget(self):
        calls = []
        def transport(*args):
            calls.append(args)
            raise RemoteError("HTTP 401", fatal=True)
        client = RemoteClient("http://test.invalid/v1/chat/completions", "mock", transport=transport)
        with self.assertRaisesRegex(RemoteError, "401"):
            client.chat("probe", {}, GENERATION, lambda r: r, Usage())
        self.assertEqual(len(calls), 1)
        with self.assertRaises(BudgetExceeded):
            MockQwen().client(budget=Budget(tokens=10)).chat("probe", {}, GENERATION, lambda r: r, Usage())

    def test_probe_and_null_scores(self):
        self.assertEqual(probe_api(MockQwen().client(), GENERATION)["structured_json"], "ok")
        self.assertIsNone(judge_scores(dict.fromkeys(SCORES))["emotion_score"])
        with self.assertRaises(ValueError):
            judge_scores({**dict.fromkeys(SCORES), "emotion_score": True})

    def test_checkpoint_identity_and_torn_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "predictions.jsonl"
            Journal(file, "abc", "B0").append({"sample_id": "s1", "status": "success"})
            with file.open("ab") as stream:
                stream.write(b'{"sample_id":')
            journal = Journal(file, "abc", "B0")
            self.assertEqual(list(journal.latest), ["s1"])
            with self.assertRaises(ValueError):
                Journal(file, "different", "B0")
            with self.assertRaises(ValueError):
                Journal(file, "abc", "B0", resume=False)

    def test_automatic_metrics(self):
        scores = per_sample("中ไทย", "ไทย", 1000)
        self.assertEqual(scores["character_edit_distance"], 1)
        self.assertTrue(scores["chinese_leakage"])
        self.assertEqual(scores["characters_per_second"], 4)
        self.assertAlmostEqual(corpus_scores(["ทดสอบภาษาไทย"], ["ทดสอบภาษาไทย"])["bleu_score"],
                               100, places=6)


if __name__ == "__main__":
    unittest.main()
