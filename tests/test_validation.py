"""Model-free checks for the RefCOCO+ split, run identity and sweep inputs."""
import csv
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments/common")]
from experiments.validation_lambda import prepare_manifest as prep
from experiments.validation_lambda.summarize import checked_runs
from run_identity import checkpoint_identity, start_run


class ValidationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_paper_records(self):
        with prep.CONFIG.with_name(prep.SPEC["paper_ids"]).open() as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 300)
        for field in ("source_image_id", "source_question_id"):
            self.assertEqual(len({r[field] for r in records}), 300)
        self.assertEqual(Counter(r["stratum"] for r in records), prep.SPEC["strata"])
        with self.assertRaisesRegex(ValueError, "Expected one record"):
            prep.paper_sample({})

    def test_default_and_explicit_resampling(self):
        for options, seed in [([], None), (["--resample"], 123), (["--seed", "31"], 31),
                              (["--resample", "--seed", "42"], 42)]:
            args = ["prepare", "--source-dir", str(self.root), "--output-dir", str(self.root), *options]
            with self.subTest(options=options), patch.object(sys, "argv", args), \
                 patch.object(prep, "read_source", return_value={}), \
                 patch.object(prep, "paper_sample") as fixed, patch.object(prep, "resample") as sample:
                fixed.return_value = sample.return_value = []
                prep.main()
                if seed is None:
                    fixed.assert_called_once_with({})
                    sample.assert_not_called()
                else:
                    fixed.assert_not_called()
                    sample.assert_called_once_with({}, seed)

    def test_resume_checks_inputs_without_overwriting(self):
        model = self.root / "model"
        model.mkdir()
        weights = model / "test.safetensors"
        weights.write_bytes(b"original")
        args = dict(seed=7, controls=["real"], manifest_sha256="a", lambdas=[0.0, 0.6],
                    checkpoint=checkpoint_identity(model))
        out = self.root / "run"
        start_run(out, args, False, key="run_key")
        (out / "results.jsonl").write_text('{"run_key":"1:real:0"}\n')
        before = (out / "config.json").read_bytes()
        self.assertIn("1:real:0", start_run(out, args, True, key="run_key"))
        weights.write_bytes(b"updated weights")
        for field, val in dict(seed=8, controls=["blank"], manifest_sha256="b", lambdas=[0.6],
                               checkpoint=checkpoint_identity(model)).items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                start_run(out, {**args, field: val}, True, key="run_key")
        self.assertEqual((out / "config.json").read_bytes(), before)
        (out / "config.json").unlink()
        with self.assertRaisesRegex(ValueError, "Missing config"):
            start_run(out, args, True, key="run_key")

    def runs(self):
        grid = prep.SPEC["lambda_values"]
        metrics = dict(loc_acc_iou50=True, object_cov50=True, area_ratio=0.2)
        with prep.CONFIG.with_name(prep.SPEC["paper_ids"]).open() as stream:
            rows = [dict(row, id=str(i), expression="target", gt_box_xyxy=[0, 0, 1, 1],
                         lambda_results={str(k): dict(metrics=metrics) for k in grid})
                    for i, row in enumerate(csv.DictReader(stream))]
        paths = []
        for model in prep.SPEC["backbones"]:
            path = self.root / model
            path.mkdir()
            paths.append(path)
            (path / "config.json").write_text(json.dumps(dict(backbone=model, lambdas=grid)))
            (path / "results.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        return paths

    def test_distinct_models_and_grid(self):
        paths = self.runs()
        self.assertEqual(len(checked_runs(paths)), 900)
        with self.assertRaisesRegex(ValueError, "distinct"):
            checked_runs(paths[:2] + [paths[0]])
        config = paths[-1] / "config.json"
        values = json.loads(config.read_text())
        config.write_text(json.dumps(dict(values, backbone="qwen25")))
        with self.assertRaisesRegex(ValueError, "one run each"):
            checked_runs(paths)
        config.write_text(json.dumps(dict(values, lambdas=[0.0])))
        with self.assertRaisesRegex(ValueError, "grids differ"):
            checked_runs(paths)

    def test_reject_incomplete_or_misaligned_sweeps(self):
        paths = self.runs()
        result = paths[-1] / "results.jsonl"
        lines = result.read_text().splitlines()
        result.write_text("\n".join(lines[:-1]))
        with self.assertRaisesRegex(ValueError, "300"):
            checked_runs(paths)
        for change in [dict(id="1"), dict(source_question_id="unmatched"), dict(expression="different"),
                       dict(lambda_results={})]:
            first = dict(json.loads(lines[0]), **change)
            result.write_text("\n".join([json.dumps(first)] + lines[1:]))
            with self.subTest(change=change), self.assertRaises(ValueError):
                checked_runs(paths)
