import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import extract_visual_features_coco2014 as extractor


class Inputs(dict):
    def to(self, device):
        return self


class FakeProcessor:
    size = {'shortest_edge': 224}
    crop_size = {'height': 224, 'width': 224}
    do_resize = True
    do_center_crop = True
    def to_json_string(self):
        return json.dumps({"size": {"shortest_edge": 224}, "crop_size": {"height": 224, "width": 224}})

    def __call__(self, images, return_tensors):
        return Inputs(count=len(images))


class FakeModel(torch.nn.Module):
    def __init__(self, revision):
        super().__init__()
        self.config = SimpleNamespace(
            _commit_hash=revision,
            hidden_size=768, patch_size=16, image_size=224,
            to_json_string=lambda: json.dumps({"hidden_size": 768, "patch_size": 16}),
        )

    def forward(self, count):
        return SimpleNamespace(last_hidden_state=torch.ones(count, 197, 768))


class VisualExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        annotations = self.root / "datasets/coco/annotations"
        annotations.mkdir(parents=True)
        self.images = self.root / "datasets/coco/images/val2014"
        self.images.mkdir(parents=True)
        Image.new("RGB", (320, 240)).save(self.images / "image.jpg")
        self.annotation = annotations / "captions_val2014.json"
        self.annotation.write_text(json.dumps({"images": [{"id": 42, "file_name": "image.jpg"}]}))
        self.output = self.root / "features/visual_clip"

    def run_extractor(self, *extra):
        args = ["extract_visual_features_coco2014.py", "--root", str(self.root),
                "--device", "cpu", "--splits", "val2014", *extra]
        with patch("sys.argv", args), contextlib.redirect_stdout(io.StringIO()), \
                patch.object(extractor, "hf_hub_download",
                             side_effect=lambda repo_id, filename, revision: str(
                                 self.root / "snapshots" / (revision or "a" * 40) / filename)), \
                patch.object(extractor.CLIPImageProcessor, "from_pretrained", return_value=FakeProcessor()), \
                patch.object(extractor.CLIPVisionModel, "from_pretrained",
                             side_effect=lambda name, revision: FakeModel(revision or "a" * 40)):
            extractor.main()

    def test_clip_shape_manifest_and_existing_cache(self):
        self.run_extractor("--revision", "a" * 40)
        path = self.output / "val2014/42.pt"
        self.assertEqual(tuple(torch.load(path, weights_only=True).shape), (196, 768))
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["backbone"], "clip")
        self.assertEqual(manifest["model"], "openai/clip-vit-base-patch16")
        self.assertEqual(manifest["resolved_revision"], "a" * 40)
        self.assertEqual(manifest["processor"]["size"]["shortest_edge"], 224)
        before = path.read_bytes()
        self.run_extractor("--revision", "a" * 40)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(json.loads((self.output / "report_val2014.json").read_text())["skipped"], 1)

    def test_rejects_non_clip_backbones(self):
        for backbone in ("vit", "all"):
            with self.subTest(backbone=backbone), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    self.run_extractor("--backbone", backbone)
                self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.output.exists())

    def test_missing_input_fails(self):
        self.annotation.unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_extractor()

    def test_changed_revision_is_rejected(self):
        self.run_extractor("--revision", "a" * 40)
        with self.assertRaisesRegex(ValueError, "provenance differs"):
            self.run_extractor("--revision", "b" * 40)

    def test_invalid_cache_and_image_failure_are_reported(self):
        self.run_extractor()
        path = self.output / "val2014/42.pt"
        for value in (torch.zeros(1), torch.full((196, 768), float("nan")), torch.full((196, 768), float("inf"))):
            with self.subTest(shape=value.shape):
                torch.save(value, path)
                before = path.read_bytes()
                with self.assertRaisesRegex(RuntimeError, "INCOMPLETE"):
                    self.run_extractor()
                self.assertEqual(path.read_bytes(), before)
                report = json.loads((self.output / "report_val2014.json").read_text())
                self.assertFalse(report["complete"])
                self.assertEqual(report["errors"][0]["stage"], "cache")
        path.write_bytes(b"broken tensor")
        with self.assertRaisesRegex(RuntimeError, "INCOMPLETE"):
            self.run_extractor()
        path.unlink()
        self.images.joinpath("image.jpg").write_bytes(b"broken image")
        with self.assertRaisesRegex(RuntimeError, "INCOMPLETE"):
            self.run_extractor()
        report = json.loads((self.output / "report_val2014.json").read_text())
        self.assertEqual(report["errors"][0]["stage"], "image")

    def test_rejects_processor_geometry_outside_report(self):
        with patch.object(FakeProcessor, "crop_size", {"height": 256, "width": 256}):
            with self.assertRaisesRegex(ValueError, "center crop 224"):
                self.run_extractor()
        self.assertFalse(self.output.exists())
    def test_rejects_unresolved_revision(self):
        with patch("sys.argv", ["extract_visual_features_coco2014.py", "--root", str(self.root),
                                "--splits", "val2014", "--device", "cpu"]), \
                patch.object(extractor, "hf_hub_download", return_value=str(self.root / "config.json")):
            with self.assertRaisesRegex(ValueError, "immutable CLIP snapshot"):
                extractor.main()
        self.assertFalse(self.output.exists())
