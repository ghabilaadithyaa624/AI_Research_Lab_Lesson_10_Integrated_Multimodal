import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import Request

from multimodal_agent import (
    SAMPLES, analyze_document, approve_run, ask_ollama, connection, digest,
    initialize, load_verified_draft, parse_json_reply, read_image, review_run,
    run_pipeline, safe_file, score_inventory, status_run, validate_vision,
)
from diagnose_scene import diagnose


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / "workspace"
        initialize(self.base)

    def test_init_preserves_existing_files(self):
        doc = self.base / "input/project_brief.md"
        doc.write_text("My modifications", encoding="utf-8")
        initialize(self.base)
        self.assertEqual(doc.read_text(encoding="utf-8"), "My modifications")

    def test_mock_pipeline_and_approval(self):
        run_id = run_pipeline(self.base, provider="mock")
        with connection(self.base) as con:
            row = con.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        draft = load_verified_draft(self.base, row)
        self.assertEqual(draft["sample_label_evaluation"]["f1"], 1.0)
        self.assertEqual(draft["state"], "pending_review")
        self.assertFalse((self.base / "reports" / f"{run_id}.md").exists())
        with self.assertRaisesRegex(ValueError, "reviewed"):
            approve_run(run_id, self.base)
        review_run(run_id, self.base)
        output = approve_run(run_id, self.base)
        self.assertIn("SHA-256", output.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "reviewed"):
            approve_run(run_id, self.base)

    def test_source_change_blocks_approval(self):
        run_id = run_pipeline(self.base)
        review_run(run_id, self.base)
        with (self.base / "input/project_brief.md").open("a", encoding="utf-8") as f:
            f.write("\nTampered!")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            approve_run(run_id, self.base)

    def test_draft_change_blocks_approval(self):
        run_id = run_pipeline(self.base)
        review_run(run_id, self.base)
        with (self.base / "drafts" / f"{run_id}.json").open("a", encoding="utf-8") as f:
            f.write("\n ")
        with self.assertRaisesRegex(ValueError, "Draft changed"):
            approve_run(run_id, self.base)

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            run_pipeline(self.base, document="../project_brief.md")
        with self.assertRaises(ValueError):
            run_pipeline(self.base, image="..\\scene_03.png")

    def test_symlink_rejected_if_supported(self):
        link = self.base / "input" / "link.md"
        try:
            link.symlink_to(self.base / "input" / "project_brief.md")
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks unavailable on this system")
        with self.assertRaises(ValueError):
            run_pipeline(self.base, document="link.md")

    def test_scoring(self):
        pred = [{"color": "green", "shape": "square"}]
        ref = [{"color": "green", "shape": "square"}, {"color": "orange", "shape": "triangle"}]
        self.assertEqual(score_inventory(pred, ref), {
            "tp": 1, "fp": 0, "fn": 1, "precision": 1.0, "recall": 0.5, "f1": 0.6667,
        })

    def test_model_json_validation(self):
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            parse_json_reply("this isn't JSON")
        with self.assertRaises(ValueError):
            validate_vision({"objects": [{"color": "red", "shape": "elephant"}]})

    def test_api_loopback_payload(self):
        class MockHTTP:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, *args):
                return json.dumps({"message": {"content": '{"objects": [], "summary": ""}'}}).encode()
        captured = {}
        def fake_urlopen(req: Request, timeout):
            captured["req"] = req
            captured["timeout"] = timeout
            return MockHTTP()
        with patch("multimodal_agent.request.urlopen", side_effect=fake_urlopen):
            answer = ask_ollama("qwen2.5vl:3b", "test", b"abc")
        self.assertEqual(answer["objects"], [])
        self.assertEqual(captured["req"].full_url, "http://127.0.0.1:11434/api/chat")
        payload = json.loads(captured["req"].data)
        self.assertEqual(base64.b64decode(payload["messages"][0]["images"][0]), b"abc")
        self.assertEqual(payload["keep_alive"], "0")

    def test_diagnose_saved_scene(self):
        example = {
            "image": "scene_03.png",
            "parsed": {"objects": [{"color": "orange", "shape": "triangle"}]},
            "raw_model_response": "{...}",
        }
        pred = self.base / "test_prediction.json"
        pred.write_text(json.dumps(example), encoding="utf-8")
        result = diagnose(pred, SAMPLES / "ground_truth.json")
        self.assertEqual(result["metrics"]["tp"], 1)
        self.assertEqual(result["metrics"]["fn"], 2)

    def test_reject_unknown_id(self):
        with self.assertRaisesRegex(ValueError, "Unknown run ID"):
            review_run("111111111111", self.base)


if __name__ == "__main__":
    unittest.main()
