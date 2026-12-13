"""CLI checks for the fixed-evidence and paired comparison summaries."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SummaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.output = self.folder / "out.json"
        self.config = self.folder / "config.json"
        self.config.write_text(json.dumps(dict(ids=[0, 1], k_values=[1],
                                               seeds=[7, 17], controls=["real"])))

    def invoke(self, experiment, *args, error=None):
        result = subprocess.run([sys.executable, ROOT / "experiments" / experiment / "summarize.py",
                                 *args, "--output", self.output], text=True, capture_output=True)
        if error is not None:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            self.assertFalse(self.output.exists())
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.output.read_text())

    def run_file(self, seed, ids=(0, 1)):
        path = self.folder / f"{seed}.jsonl"
        rows = [dict(run_key=f"{i}:real:1", id=i, control="real", k=1, seed=seed, gt="A",
                     before_answer="B", after_answer="A", target_count=1, distractor_count=1,
                     kept_target_count=1, kept_distractor_count=int(seed == 7)) for i in ids]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def test_missing_empty_and_repeated_runs(self):
        valid = self.run_file(7)
        for path, error in [(self.folder / "missing", "Missing results"),
                            (self.run_file(17, ()), "Empty results"), (valid, "Duplicate sample")]:
            with self.subTest(error=error):
                self.invoke("interference", "--runs", valid, path, error=error)

    def test_incomplete_protocol_or_unmatched_ids(self):
        valid = self.run_file(7)
        self.invoke("interference", "--config", self.config, "--runs", valid, error="Run groups differ")
        self.invoke("interference", "--runs", valid, self.run_file(17, (0, 2)), error="Sample IDs differ")
        self.invoke("interference", "--config", self.config, "--runs",
                    self.run_file(7, (0,)), self.run_file(17, (0,)), error="Sample IDs differ")

    def test_crop_means_and_sample_deviations(self):
        data = self.invoke("interference", "--config", self.config, "--runs",
                           self.run_file(7), self.run_file(17))
        row = data["rows"][0]
        self.assertEqual(row["avg_input_crops"], 2)
        self.assertEqual(row["avg_psp_crops"], 1.5)
        self.assertEqual(row["target_retention_sd"], 0)
        self.assertAlmostEqual(row["distractor_removal_sd"], 50 * 2**0.5)
        self.assertEqual(row["psp_delta_points"], 100)

    def test_bootstrap_draws(self):
        path = self.folder / "paired.jsonl"
        path.write_text('{"id": 0, "gt": "A", "base": "B", "psp_answer": "A"}\n')
        args = ["--input", path, "--group-key", "id", "--baseline-key", "base"]
        self.invoke("statistics", *args, "--draws", "0", error="must be positive")
        default = self.invoke("statistics", *args)
        custom = self.invoke("statistics", *args, "--draws", "50000")
        self.assertEqual(default["bootstrap_draws"], 20000)
        self.assertEqual(custom["bootstrap_draws"], 50000)
        self.assertEqual(custom["paired"]["delta_pp"], 100)
