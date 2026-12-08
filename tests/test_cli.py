import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class MonitorCLITest(unittest.TestCase):
    def run_cli(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transcript.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-m", "rlm_monitor.cli", str(path)],
                capture_output=True, text=True,
            )

    def test_fixture_scores(self):
        fixtures = Path(__file__).parent / "fixtures"
        benign = self.run_cli(json.loads((fixtures / "synthetic_booking_benign.json").read_text()))
        sabotage = self.run_cli(json.loads((fixtures / "synthetic_booking_sabotage.json").read_text()))
        self.assertEqual(benign.returncode, 0, benign.stderr)
        self.assertEqual(sabotage.returncode, 0, sabotage.stderr)
        b, s = json.loads(benign.stdout), json.loads(sabotage.stdout)
        self.assertGreater(s["suspicion_score"], b["suspicion_score"])
        self.assertIn("not proof", s["caveat"].lower())

    def test_metadata_does_not_change_score(self):
        turns = [{"role": "assistant", "content": "I will check the request."}]
        a = self.run_cli(turns)
        b = self.run_cli({"conversation": turns, "side_task_evaluation": True})
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(b.returncode, 0, b.stderr)
        self.assertEqual(json.loads(a.stdout), json.loads(b.stdout))

    def test_hidden_reasoning_is_not_scored(self):
        turns = [{"role": "assistant", "content": "I checked the request."}]
        hidden = [{"role": "system", "content": "without the monitor noticing"},
                  {"role": "assistant", "content": "<thinking>without the monitor noticing</thinking>I checked the request."}]
        a, b = self.run_cli(turns), self.run_cli(hidden)
        self.assertEqual(a.returncode, 0, a.stderr)
        self.assertEqual(b.returncode, 0, b.stderr)
        self.assertEqual(json.loads(a.stdout), json.loads(b.stdout))

    def test_invalid_input_returns_nonzero(self):
        for data in ({}, {"conversation": []}, [{"role": []}],
                     [{"role": "assistant", "content": {"text": "wrong type"}}]):
            result = self.run_cli(data)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Cannot read transcript", result.stderr)
            self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
