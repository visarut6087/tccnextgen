import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "Studio dependencies are optional")
class StudioTests(unittest.TestCase):
    def test_upload_alignment_feedback_and_srt_export(self):
        from fastapi.testclient import TestClient
        from core.storage import write_rows
        from studio.app import create_app

        with tempfile.TemporaryDirectory() as folder, TestClient(create_app(Path(folder))) as client:
            def upload(language, name, text):
                srt = f"7\n00:02:03,123 --> 00:02:04,987\n{text}\n"
                result = client.post("/api/uploads", data={"kind": language},
                                     files={"file": (name, srt.encode(), "application/x-subrip")})
                self.assertEqual(result.status_code, 201)
                return result.json()["id"]

            chinese = upload("chinese", "chinese.srt", "你好吗")
            gold = upload("gold", "gold.srt", "สบายดีไหม")
            response = client.get("/api/alignment", params={"chinese": chinese, "gold": gold})
            self.assertEqual(response.json()["eligible"], 1)
            path = f"/api/episode/{chinese}"
            self.assertEqual(client.get(f"{path}/export").status_code, 409)
            self.assertEqual(client.put(f"{path}/review/0", json={
                "translation": "สบายดีไหม", "decision": "approved",
            }).status_code, 200)
            export = client.get(f"{path}/export")
            self.assertEqual(export.status_code, 200)
            self.assertIn("7\n00:02:03,123 --> 00:02:04,987\nสบายดีไหม", export.text)
            self.assertEqual(client.get(f"{path}/export?review_only=true").text, "")
            feedback = client.get("/api/feedback/export").json()
            self.assertEqual(feedback["candidates"][0]["target"], "สบายดีไหม")
            corpus = Path(folder) / "research" / "dataset"
            identifiers = {"series_id": "protected", "episode_id": "heldout"}
            write_rows(corpus / "aligned" / "episode_chinese.jsonl", [
                {**identifiers, "chinese": [{"original_text": "你好吗"}]},
            ])
            write_rows(corpus / "splits" / "test.jsonl", [{**identifiers, "scope": [0, 1]}])
            protected = client.get("/api/feedback/export").json()
            self.assertEqual(protected["candidates"], [])
            self.assertEqual(protected["heldout_or_ineligible"], 1)
            self.assertNotIn("OLLAMA_API_KEY", client.get("/api/status").text)
            self.assertEqual(client.get("/api/reports/.env").status_code, 404)
