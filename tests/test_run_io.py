"""Regression checks for run identity, aggregation and answer parsing."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def module(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class RunIO(unittest.TestCase):
    def test_rtp_resume_rejects_another_dataset(self):
        sys.path[:0] = [str(ROOT / "rtp/runtime"), str(ROOT / "rtp/hsar"), str(ROOT / "rtp/psp")]
        import rtp_runtime as runtime
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            configuration = {"model": "synthetic"}
            stored = {
                **configuration, "artifact_schema_version": runtime.ARTIFACT_SCHEMA_VERSION,
                "dataset": "vstar", "dataset_path": str(root / "first.json"),
                "workspace_root": str(root),
            }
            (root / "config.json").write_text(json.dumps(stored))
            args = argparse.Namespace(output_dir=root, dataset="vstar",
                dataset_path=root / "another.json", workspace_root=root, resume=True)
            with self.assertRaisesRegex(ValueError, "Resume configuration does not match"):
                runtime.run_evaluation(SimpleNamespace(), args, configuration)

    def test_option_parser_rejects_words_and_ambiguous_labels(self):
        evaluator = module("hide_parser_test", "baselines/hide/qwen3/evaluate_vstar.py")
        for value in ["red", "black", "A or B", "cannot determine"]:
            self.assertIsNone(evaluator.extract_option(value), value)
        for value in ["B", "(B)", "B. blue", "<FINAL_OUTPUT>B</FINAL_OUTPUT>"]:
            self.assertEqual(evaluator.extract_option(value), "B", value)

    def test_grid_summary_can_be_repeated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cell = root / "cell"
            cell.mkdir()
            (cell / "config.json").write_text(json.dumps({"alpha": .7, "lambda": .6}))
            (cell / "summary.json").write_text(json.dumps({
                "completed_samples": 1, "hsar_correct": 0, "psp_correct": 1,
            }))
            command = [sys.executable, str(ROOT / "experiments/common/summarize_grid.py"),
                       "--run-roots", str(root), "--output", str(root / "summary.json")]
            subprocess.run(command, check=True, capture_output=True)
            first = (root / "summary.json").read_text()
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(first, (root / "summary.json").read_text())
            self.assertEqual(len(json.loads(first)["rows"]), 1)

    def test_base_resume_rejects_another_checkpoint_before_loading(self):
        runner = module("base_identity_test", "scripts/run_base.py")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            data = root / "data.json"
            data.write_text("[]")
            run = root / "run"
            run.mkdir()
            args = argparse.Namespace(
                backbone="qwen25", dataset="vstar", model_path=model,
                dataset_path=data, workspace_root=root, max_pixels=16384,
                max_tiles=36, vision_microbatch_size=8,
                language_mlp_chunk_size=2048, language_norm_chunk_size=2048,
            )
            configuration = runner.run_configuration(args)
            configuration["model_path"] = str(root / "another_checkpoint")
            (run / "config.json").write_text(json.dumps(configuration))
            (run / "results.jsonl").write_text('{"id":"0"}\n')
            argv = ["run_base.py", "--backbone", "qwen25", "--dataset", "vstar",
                    "--model-path", str(model), "--dataset-path", str(data),
                    "--workspace-root", str(root), "--output-dir", str(run), "--resume"]
            with patch.object(sys, "argv", argv), patch.object(runner, "load_module") as load:
                with self.assertRaisesRegex(ValueError, "Resume inputs/settings differ"):
                    runner.main()
                load.assert_not_called()

    def test_qwen3_control_uses_its_answer_instruction(self):
        bridge = module("control_model_test", "experiments/common/model_api.py")
        api = bridge.ModelAPI.__new__(bridge.ModelAPI)
        api.backbone = "qwen3"
        api.cfg = {"answer_max_new_tokens": 16}
        api.model = api.processor = None
        api.adapter = SimpleNamespace(render_records=lambda image, records: ["crop"])
        prompts = []
        instruction = "\nReturn exactly one uppercase option letter."
        def messages(images, prompt):
            prompts.append(prompt)
            return prompt
        api.m = SimpleNamespace(
            ANSWER_INSTRUCTION=instruction, messages=messages,
            get_inputs=lambda *args: (None, None, None, {}, None),
            messages2out=lambda *args, **kwargs: (["A"], None),
            answer_letter=lambda raw: raw,
        )
        api.answer({"Text": "Which color?", "image": "unused"}, [{"boxes": [[0, 0, 1, 1]]}])
        self.assertEqual(prompts, ["Which color?" + instruction])


if __name__ == "__main__":
    unittest.main()
