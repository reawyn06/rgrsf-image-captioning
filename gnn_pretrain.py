"""Predict RelTR pseudo-labels with predicate inputs masked on every edge."""
import torch
from torch import nn
from torch.nn import functional as F

from grsf.model import geometry

BLOCKS = ("node", "geom", "edge", "gnn")


def freeze_graph(model):
    for name in BLOCKS:
        getattr(model, name).requires_grad_(False).eval()


def predict_predicates(model, head, batch):
    visual = batch["visual"]
    mask = batch["entity_patch_overlap"]
    weights = mask / mask.sum(-1, keepdim=True).clamp_min(1e-6)
    region = torch.einsum("mp,mpd->md", weights, visual[batch["graph_id"]])
    boxes = batch["entity_bbox_original"]
    valid = batch["entity_region_valid"].to(visual.dtype)[:, None]
    nodes = model.node(torch.cat([model.objects(batch["entity_label_id"]), region, boxes, valid], -1))
    edges = batch["edge_index"]
    geo = geometry(boxes, edges, model.config.geometry_epsilon, model.config.geometry_log_clip)
    # All edges are masked, including parallel and reverse edges.
    masked = region.new_zeros((edges.shape[1], model.predicates.embedding_dim))
    edge_features = model.edge(torch.cat([masked, model.geom(geo)], -1))
    for layer in model.gnn:
        nodes = layer(nodes, edge_features, edges)
    subject, obj = edges
    return head(torch.cat([nodes[subject], nodes[obj], edge_features], -1))


def pretrain(model, train, validation, args, device, provenance, move_batch, save):
    run = args.run_dir
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f"Pretrain directory not empty: {run}")
    run.mkdir(parents=True, exist_ok=True)
    dim = model.config.hidden_dim
    head = nn.Linear(3 * dim, model.predicates.num_embeddings).to(device)
    parameters = [p for name in BLOCKS for p in getattr(model, name).parameters()]
    optimizer = torch.optim.AdamW([*parameters, *head.parameters()], lr=args.lr)
    best = float("inf")
    for epoch in range(args.pretrain_epochs):
        for training, loader in ((True, train), (False, validation)):
            model.train(training)
            head.train(training)
            loss_sum = correct = count = 0
            with torch.set_grad_enabled(training):
                for batch in loader:
                    if not batch["predicate_label_id"].numel():
                        continue
                    batch = move_batch(batch, device)
                    labels = batch["predicate_label_id"]
                    logits = predict_predicates(model, head, batch)
                    loss = F.cross_entropy(logits, labels)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite predicate loss")
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_([*parameters, *head.parameters()], 1.)
                        optimizer.step()
                    count += labels.numel()
                    loss_sum += loss.item() * labels.numel()
                    correct += logits.argmax(-1).eq(labels).sum().item()
            if not count:
                raise ValueError("No predicate targets in split")
            average = loss_sum / count
            split = "train" if training else "val"
            line = f"epoch={epoch + 1} {split}_predicate_ce={average:.6f} accuracy={correct / count:.6f}"
            print(line, flush=True)
            with (run / "history.txt").open("a", encoding="utf-8") as log:
                print(line, file=log)
            if not training and average < best:
                best = average
                save(run / "best_predicate.pt", {
                    "provenance": provenance, "epoch": epoch + 1,
                    "val_predicate_ce": best,
                    "blocks": {name: getattr(model, name).state_dict() for name in BLOCKS},
                })
