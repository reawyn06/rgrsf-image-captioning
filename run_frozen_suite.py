"""Pretrain one GNN per seed and train five caption variants."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SEEDS = (49, 206, 1404)
VARIANTS = ("A10", "A11", "B1", "B2", "B3")
SUITE = "suite_frozen_predicate_ep5_ce40_pat10_all"


def run(script, *args):
    command = [sys.executable, str(ROOT / script), *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def check_evaluation(folder, checkpoint, variant, seed, split, metrics):
    required = ("predictions", "references", "protocol")
    if not all((folder / f"{name}.json").is_file() for name in required):
        raise SystemExit(f"Incomplete evaluation: {folder}")
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    with checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    expected = dict(checkpoint_sha256=checkpoint_hash, variant=variant, seed=seed,
                    split=split, metrics_profile=metrics, subset=False)
    decoding = protocol.get("decoding", {})
    if (any(protocol.get(key) != value for key, value in expected.items())
            or (decoding.get("beams"), decoding.get("alpha"), decoding.get("max_tokens")) != (2, 0.8, 31)):
        raise SystemExit(f"Existing evaluation has a different checkpoint or protocol: {folder}. Use a new --eval-tag.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "evaluate"), default="train")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--metrics", choices=("core", "full"), default="full")
    parser.add_argument("--eval-tag", help="Result suffix; default: b2_lp08_<metrics>")
    parser.add_argument("--train-graph", type=Path)
    parser.add_argument("--val-graph", type=Path)
    parser.add_argument("--test-graph", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    eval_tag = args.eval_tag or f"b2_lp08_{args.metrics}"
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", eval_tag):
        parser.error("--eval-tag may contain only letters, numbers, underscores and hyphens")
    for seed in args.seeds:
        pre = ROOT / "runs" / "gnn_predicate_ep5" / f"A11_seed{seed}"
        best = pre / "best_predicate.pt"
        done = pre / "completed.txt"
        common = ("--seed", seed, "--caption-policy", "one-per-image", "--batch-size", 8,
                  "--accumulation", 2, "--workers", 2, "--lr", "0.0001",
                  "--scheduler", "none", "--schedule-epochs", 40, "--device", "cuda")
        if args.train_graph is not None:
            common += ("--train-graph", args.train_graph)
        if args.val_graph is not None:
            common += ("--val-graph", args.val_graph)
        for variant in args.variants:
            tag = f"{variant}_seed{seed}"
            folder = ROOT / "runs" / SUITE / tag
            if args.stage == "train":
                marker = folder / "completed.txt"
                if marker.is_file() and (folder / "best_val_cider.pt").is_file():
                    print(f"Skip completed training: {folder}", flush=True)
                    continue
                last = folder / "last.pt"
                if last.is_file() and not args.resume:
                    raise SystemExit(f"Existing checkpoint: {last}. Add --resume to continue.")
                if not last.is_file() and folder.exists() and any(folder.iterdir()):
                    raise SystemExit(f"Incomplete Frozen CE run without last.pt: {folder}")
                if not (best.is_file() and done.is_file()):
                    if pre.exists() and any(pre.iterdir()):
                        raise SystemExit(f"Incomplete predicate pretrain: {pre}")
                    run("train_grsf_frozen.py", *common, "--variant", "A11",
                        "--run-dir", pre, "--pretrain-epochs", 5)
                    if not best.is_file():
                        raise SystemExit(f"Missing checkpoint: {best}")
                    done.write_text("complete\n", encoding="utf-8")
                resume = ("--resume",) if last.is_file() else ()
                run("train_grsf_frozen.py", *common, "--variant", variant,
                    "--run-dir", folder, "--frozen-gnn", best, "--epochs", 40,
                    "--patience", 10, "--min-delta", 0, *resume)
                if not (folder / "best_val_cider.pt").is_file():
                    raise SystemExit(f"Missing caption checkpoint: {folder}")
                marker.write_text("complete\n", encoding="utf-8")
            else:
                graph = args.test_graph if args.split == "test" else args.val_graph
                out = ROOT / "results" / SUITE / f"{tag}_{args.split}_{eval_tag}"
                checkpoint = folder / "best_val_cider.pt"
                if not checkpoint.is_file():
                    raise SystemExit(f"Missing checkpoint: {checkpoint}")
                if out.exists():
                    check_evaluation(out, checkpoint, variant, seed, args.split, args.metrics)
                    if (out / "metrics.json").is_file() or (out / "metrics_java8.json").is_file():
                        print(f"Skip completed evaluation: {out}", flush=True)
                        continue
                    run("score_predictions.py", "--evaluation-dir", out,
                        "--metrics", args.metrics, "--output-name", "metrics_java8")
                else:
                    graph_args = ("--graph-dir", graph) if graph is not None else ()
                    run("evaluate_grsf.py", "--checkpoint", checkpoint,
                        "--split", args.split,
                        "--out-dir", out, "--num-beams", 2, "--length-penalty", 0.8,
                        "--max-tokens", 31, "--batch-size", 8, "--metrics", args.metrics,
                        "--device", "cuda", *graph_args)


if __name__ == "__main__":
    main()
