"""Check aggregation of the runtime's append-only session log."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class EfficiencyTest(unittest.TestCase):
    def test_runtime_sessions_without_ids(self):
        script = Path(__file__).resolve().parents[1] / "experiments/efficiency/summarize.py"
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "summary.json").write_text(json.dumps({
                "total_execution_wall_seconds": 5.0,
                "crop_observation_forwards": 3, "answer_forwards": 2,
            }))
            (run / "results.jsonl").write_text(json.dumps({
                "id": "synthetic", "timing": {"elapsed_wall_seconds": 4.0},
            }) + "\n")
            # Each invocation, including a no-op resume, appends one record.
            (run / "execution_sessions.jsonl").write_text("\n".join(
                json.dumps({"elapsed_wall_seconds": seconds, "successful_samples_this_session": count})
                for seconds, count in [(4.5, 1), (0.5, 0)]
            ) + "\n")
            output = run / "efficiency.json"
            subprocess.run([sys.executable, str(script), "--run", str(run),
                            "--output", str(output)], check=True, capture_output=True)
            result = json.loads(output.read_text())
            self.assertEqual(result["execution_sessions"], 2)
            self.assertEqual(result["samples"], 1)
            self.assertEqual(result["total_execution_wall_seconds"], 5.0)
            self.assertEqual(result["mean_per_sample_wall_seconds"], 4.0)
            self.assertEqual(result["crop_observation_forwards"], 3)


if __name__ == "__main__":
    unittest.main()
