"""CPU checks for the transfer split, paired statistics and selector controls."""
import hashlib
import json
import os
from pathlib import Path
import sys
import runpy
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments" / name) for name in
                ("common", "selection_controls", "transfer", "statistics")]
import align
import transfer_inputs
from paired import paired
from experiments.transfer import run as transfer


class TransferTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_cluster_uses_rgb_pixels_and_dimensions(self):
        image = Image.new("RGB", (3, 2), (4, 17, 33))
        a, b, c = [self.folder / f"{i}.img" for i in range(3)]
        image.save(a, "PNG")
        image.convert("RGBA").save(b, "PNG")
        image.resize((2, 3)).save(c, "PNG")
        keys = [transfer_inputs.rgb_cluster(path) for path in (a, b, c)]
        self.assertEqual(keys[0], hashlib.sha256(b"(3, 2)" + image.tobytes()).hexdigest())
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[0], keys[2])
        self.assertEqual(paired([0, 1, 0], [1, 0, 1], keys, draws=50)["clusters"], 2)

    def test_manifest_checks_pixels_and_supports_older_rows(self):
        path = self.folder / "1.png"
        Image.new("RGB", (2, 2)).save(path)
        row = dict(id="1", image=str(path), Text="Q", gt="B")
        ref = dict(image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   text_sha256=hashlib.sha256(b"Q").hexdigest(), gt="B")
        manifest = self.folder / "manifest.json"
        with patch.object(transfer_inputs, "frozen_rows", return_value={"1": ref}), \
             patch.dict(transfer_inputs.CLUSTERS, tree=1):
            manifest.write_text(json.dumps(dict(rows=[row])))
            verified = transfer_inputs.load_rows("tree", manifest)[0]
            self.assertEqual(verified["rgb_cluster"], transfer_inputs.rgb_cluster(path))
            row["rgb_cluster"] = "wrong"
            manifest.write_text(json.dumps(dict(rows=[row])))
            with self.assertRaisesRegex(ValueError, "cluster differs"):
                transfer_inputs.load_rows("tree", manifest)

    def test_qwen_render_matches_native_pixel_payload(self):
        (self.folder / "settings.json").write_text("{}")
        with patch.dict(os.environ, RTP_NATIVE_WORKDIR=str(self.folder)):
            module = runpy.run_path(str(ROOT / "baselines/hide_transfer/qwen25/common.py"))
        image = Image.new("RGBA", (2, 3), (1, 2, 3, 4))
        expected = dict(mode="RGBA", size=[2, 3], sha256=hashlib.sha256(image.tobytes()).hexdigest())
        self.assertEqual(module["render_signature"](image), expected)

    def test_four_cells_align_by_id_and_preserve_native_fallbacks(self):
        self.assertEqual(set(align.CELLS), {"zoom_qwen25", "tree_qwen25",
                                            "zoom_internvl3", "tree_internvl3"})
        for cell in align.CELLS:
            with self.subTest(cell=cell):
                ds, model = cell.split("_")
                expected = align.frozen_rows(ds)
                rtp, hide = [], []
                qwen = model == "qwen25"
                key = "baseline_hide_answer" if qwen else "baseline_answer"
                for i, (sid, ref) in enumerate(expected.items()):
                    meta = dict(id=sid, cell=cell, gt=ref["gt"], image_sha256=ref["image_sha256"],
                                rgb_cluster=str(i % transfer_inputs.CLUSTERS[ds]))
                    answer = "ABCD"[i % 4]
                    rtp.append(dict(meta, arms=dict(base=dict(answer="B"), full=dict(answer=answer))))
                    hide.append(dict(meta, status="ok", psp_status="abstained_frontend" if qwen
                                     else "abstained", answer=answer, **{key: answer}))
                folder = self.folder / ("qwen25_hide_psp" if qwen else "psp")
                folder.mkdir(exist_ok=True)
                for path, rows in [(self.folder, rtp), (folder, reversed(hide))]:
                    (path / "results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
                result = align.align(cell, self.folder, self.folder)
                self.assertEqual(len(result), 606 if ds == "zoom" else 322)
                self.assertTrue(all(r["psp_answer"] == r["hide_answer"] == r["hide_psp_answer"]
                                    for r in result))

    def test_reject_incomplete_duplicate_or_failed_predictions(self):
        path = self.folder / "results.jsonl"
        expected = {"1": dict(gt="B", image_sha256="abc")}
        row = dict(expected["1"], id="1", cell="tree_qwen25")
        for rows in ([], [row, row], [dict(row, gt="A")], [dict(row, cell="tree_internvl3")],
                     [dict(row, image_sha256="bad")], [dict(row, status="error")],
                     [dict(row, psp_status="abstained_runtime_error")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))
                align.predictions(path, row["cell"], expected)

    def test_mismatched_clusters_are_rejected(self):
        with patch.object(align, "frozen_rows", return_value={"1": {}}), patch.object(
            align, "predictions", side_effect=[{"1": {"rgb_cluster": "a"}}, {"1": {"rgb_cluster": "b"}}]
        ):
            with self.assertRaisesRegex(ValueError, "cluster mismatch"):
                align.align("zoom_internvl3", self.folder, self.folder)

    def test_transfer_shuffle_uses_backbone_and_question_id(self):
        row = dict(id="42", image="file", gt="D", Text="?", rgb_cluster="rgb", image_sha256="sha")
        argv = ["run.py", "--dataset", "tree", "--backbone", "qwen25", "--manifest", "manifest",
                "--model-path", "checkpoint", "--output-dir", str(self.folder), "--variants", "shuffle_full"]
        with patch.object(sys, "argv", argv), patch.object(transfer, "load_rows", return_value=[row]), \
             patch("model_api.ModelAPI") as api, patch("controls.select", return_value=[0]) as select:
            records = [dict(boxes=[[0, 0, 1, 1]])]
            api.return_value.localize.return_value = dict(records=records)
            api.return_value.observe.return_value = ("singleton_shortcut", [])
            api.return_value.answer.return_value = ("D", "D")
            transfer.main()
            select.assert_any_call("shuffle_full", records, [], backbone="qwen25", sample_id="42")
        result = json.loads((self.folder / "results.jsonl").read_text())
        self.assertEqual((result["rgb_cluster"], result["cell"]), ("rgb", "tree_qwen25"))
