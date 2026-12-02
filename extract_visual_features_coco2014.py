"""Extract frozen CLIP ViT-B/16 patch features for RGRSF."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import tempfile

import torch
import transformers
from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import CLIPImageProcessor, CLIPVisionModel

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "openai/clip-vit-base-patch16"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_tensor(value):
    if not isinstance(value, torch.Tensor) or value.shape != (196, 768):
        raise ValueError("Expected a tensor with shape (196, 768)")
    if not value.is_floating_point() or not torch.isfinite(value).all():
        raise ValueError("Expected finite floating-point features")


def prepare_manifest(folder, provenance):
    path = folder / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != provenance:
            raise ValueError(f"Extraction provenance differs: {path}")
    else:
        if folder.exists() and any(folder.rglob("*.pt")):
            raise ValueError(f"Existing cache lacks provenance: {folder}. Use a separate --output-root.")
        write_json(path, provenance)


def extract_split(root, folder, split, processor, model, device, batch_size):
    annotation = root / "datasets/coco/annotations" / f"captions_{split}.json"
    rows = json.loads(annotation.read_text(encoding="utf-8"))["images"]
    output = folder / split
    output.mkdir(parents=True, exist_ok=True)
    errors = []
    pending = []
    skipped = 0
    for row in rows:
        paths = sorted({output / f"{row['id']}.pt", output / f"{row['id']:012d}.pt"})
        existing = [path for path in paths if path.exists()]
        if existing:
            try:
                values = [torch.load(path, map_location="cpu", weights_only=True) for path in existing]
                for value in values:
                    validate_tensor(value)
                if len(values) == 2 and not torch.equal(*values):
                    raise ValueError("Conflicting ordinary and zero-padded cache files")
                skipped += 1
            except Exception as error:
                errors.append(dict(image_id=row["id"], stage="cache", error=str(error)))
        else:
            pending.append(row)
    written = 0
    for start in range(0, len(pending), batch_size):
        images, valid = [], []
        for row in pending[start:start + batch_size]:
            try:
                with Image.open(root / "datasets/coco/images" / split / row["file_name"]) as image:
                    images.append(image.convert("RGB"))
                valid.append(row)
            except Exception as error:
                errors.append(dict(image_id=row["id"], stage="image", error=str(error)))
        try:
            if not images:
                continue
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                patches = model(**inputs).last_hidden_state[:, 1:, :]
            for row, value in zip(valid, patches):
                value = value.cpu().contiguous()
                validate_tensor(value)
                destination = output / f"{row['id']}.pt"
                with tempfile.NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as stream:
                    temporary = Path(stream.name)
                try:
                    torch.save(value, temporary)
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
                written += 1
        except Exception as error:
            errors.append(dict(image_ids=[row["id"] for row in valid], stage="extraction", error=str(error)))
        finally:
            for image in images:
                image.close()
    report = dict(split=split, total=len(rows), skipped=skipped, written=written,
                  complete=not errors and skipped + written == len(rows), errors=errors)
    write_json(folder / f"report_{split}.json", report)
    print(f"{split}: total={len(rows)} skipped={skipped} written={written} errors={len(errors)}")
    return report["complete"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("clip",), default="clip", help="CLIP ViT-B/16 is the RGRSF visual encoder")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--splits", nargs="+", choices=("val2014", "train2014"), default=["val2014", "train2014"])
    parser.add_argument("--revision", help="Hugging Face model and processor revision")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    root = args.root.resolve()
    splits = list(dict.fromkeys(args.splits))
    for split in splits:
        for path in (root / f"datasets/coco/annotations/captions_{split}.json",
                     root / f"datasets/coco/images/{split}"):
            if not path.exists():
                raise FileNotFoundError(path)
    output = args.output_root.resolve() if args.output_root else root / "features"
    complete = True
    config_path = Path(hf_hub_download(repo_id=MODEL_NAME, filename="config.json", revision=args.revision))
    revision = config_path.parent.name
    if config_path.parent.parent.name != "snapshots" or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("Cannot resolve an immutable CLIP snapshot revision")
    processor = CLIPImageProcessor.from_pretrained(MODEL_NAME, revision=revision)
    model = CLIPVisionModel.from_pretrained(MODEL_NAME, revision=revision).to(args.device).eval().requires_grad_(False)
    if (processor.size.get("shortest_edge") != 224
            or processor.crop_size != {"height": 224, "width": 224}
            or not processor.do_resize or not processor.do_center_crop):
        raise ValueError("RGRSF requires shortest-edge 224 and center crop 224")
    if (model.config.hidden_size, model.config.patch_size, model.config.image_size) != (768, 16, 224):
        raise ValueError("RGRSF requires CLIP ViT-B/16 with 196 patch vectors of 768 dimensions")
    # Normalize tuples and other JSON-compatible processor values before comparing.
    processor_config = json.loads(processor.to_json_string())
    provenance = dict(schema="grsf_visual_cache_1", backbone="clip", model=MODEL_NAME,
                      requested_revision=args.revision, resolved_revision=revision,
                      processor=processor_config, model_config=json.loads(model.config.to_json_string()),
                      torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                      pillow_version=Image.__version__, device=args.device, batch_size=args.batch_size,
                      extraction="RGB/last_hidden_state/exclude_CLS/float32", shape=[196, 768])
    folder = output / "visual_clip"
    prepare_manifest(folder, provenance)
    for split in splits:
        annotation = root / f"datasets/coco/annotations/captions_{split}.json"
        source = folder / f"source_{split}.json"
        expected = dict(annotation_sha256=sha(annotation))
        if source.exists() and json.loads(source.read_text()) != expected:
            raise ValueError(f"Annotation differs: {source}")
        write_json(source, expected)
        success = extract_split(root, folder, split, processor, model, args.device, args.batch_size)
        complete = success and complete
    del model, processor
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()
    if not complete:
        raise RuntimeError("Extraction INCOMPLETE. Inspect report_<split>.json for errors.")
    print("VISUAL FEATURE EXTRACTION COMPLETED")


if __name__ == "__main__":
    main()

