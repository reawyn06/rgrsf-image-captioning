"""Fine-tune a GRSF v2 CE checkpoint with self-critical sequence training."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from checkpoint_provenance import resume_config_matches

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler

from export_clean_captions import bad_ending
from grsf_eval.decoding import caption_text
from grsf_eval.metrics import CaptionScorer, scorer_metadata
from grsf_eval.runtime import generate, references, sha, write_json
from grsf_scst_reward import CiderReward
from grsf.data import CaptionDataset, collate, load_pt, resolve_graph, to_device
from grsf.early_stopping import EarlyStopping
from grsf.model import GRSF, ModelConfig


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.no_grad()
def rollout(model, memory, padding, max_tokens, unk_id):
    """Decode sampled and greedy trajectories together with identical masks."""
    size = memory.shape[0]
    memory = torch.cat((memory, memory))
    padding = torch.cat((padding, padding))
    tokens = torch.ones((2 * size, 1), dtype=torch.long, device=memory.device)
    done = torch.zeros(2 * size, dtype=torch.bool, device=memory.device)
    for _ in range(max_tokens):
        logits = model.decode(tokens, memory, padding)[:, -1, 2:].float()
        logits[:, unk_id - 2] = float('-inf')
        sampled = torch.multinomial(logits[:size].softmax(-1), 1).squeeze(1) + 2
        greedy = logits[size:].argmax(-1) + 2
        next_token = torch.cat((sampled, greedy)).masked_fill(done, 0)
        tokens = torch.cat((tokens, next_token[:, None]), dim=1)
        done |= next_token.eq(2)
        if done.all():
            break
    return tokens.split(size)


def scst_loss(model, batch, reward, vocab, max_tokens, unk_id, ce_anchor):
    memory, padding, _ = model.encode(batch)
    sampled, greedy = rollout(model, memory.detach(), padding, max_tokens, unk_id)
    advantages = []
    for image_id, sample, baseline in zip(batch['image_id'].tolist(),
                                         sampled.tolist(), greedy.tolist()):
        sample_words = caption_text(sample, vocab).split()
        greedy_words = caption_text(baseline, vocab).split()
        advantage = reward.advantage(image_id, sample_words, greedy_words)
        advantages.append(advantage - bad_ending(sample_words) + bad_ending(greedy_words))

    # Use the same masked distribution for sampling and re-scoring.
    logits = model.decode(sampled[:, :-1], memory, padding)[..., 2:].float()
    logits[..., unk_id - 2] = float('-inf')
    targets = sampled[:, 1:]
    selected = logits.log_softmax(-1).gather(-1, (targets - 2).clamp_min(0).unsqueeze(-1))
    log_prob = selected.squeeze(-1).masked_fill(targets.eq(0), 0.).sum(dim=1)
    loss = -(log_prob.new_tensor(advantages) * log_prob).sum()

    ce = 0.
    if ce_anchor:
        captions = batch['caption']
        ce_logits = model.decode(captions[:, :-1], memory, padding)
        ce_loss = F.cross_entropy(ce_logits.flatten(0, 1), captions[:, 1:].reshape(-1),
                                  ignore_index=0)
        loss = loss + ce_anchor * len(captions) * ce_loss
        ce = ce_loss.detach().item()
    return loss, sum(advantages), ce


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--ce-checkpoint', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--train-graph', type=Path)
    p.add_argument('--val-graph', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--patience', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--ce-anchor', type=float, default=1.)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--accumulation', type=int, default=2)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--max-images', type=int, default=0)
    p.add_argument('--val-max-images', type=int, default=0)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.accumulation) < 1 or min(
            a.patience, a.workers, a.max_images, a.val_max_images) < 0:
        p.error('Invalid counts')
    if not math.isfinite(a.lr) or a.lr <= 0:
        p.error('LR must be finite and positive')
    if not math.isfinite(a.ce_anchor) or a.ce_anchor < 0:
        p.error('CE anchor must be finite and nonnegative')
    root, run = a.root.resolve(), a.run_dir.resolve()
    ce = a.ce_checkpoint.resolve()
    if ce.is_relative_to(run):
        p.error('Use a separate output directory outside the CE run')
    if a.resume:
        if not (run / 'last.pt').is_file():
            p.error('No last.pt in the SCST run')
    elif run.exists():
        p.error('Use a new SCST run directory')

    device = torch.device(a.device)
    val_graph = resolve_graph(root, 'val', a.val_graph)
    parent = load_pt(ce)
    config = parent['config']
    if 'scst' in config or config['model'].get('validation_mode', 'none') != 'none':
        p.error('Expected a core CE checkpoint (A00/A01/A10/A11 or B0-B4)')
    parent_args = config['args']
    seed = parent_args['seed']
    if not a.max_images and not a.val_max_images and (
            parent_args.get('max_images') or parent_args.get('val_max_images')):
        p.error('Full SCST requires a full CE checkpoint')
    train_graph = resolve_graph(root, 'train', a.train_graph)
    if sha(train_graph / 'manifest.json') != config['train_manifest_hash']:
        p.error('Train graph differs from CE')
    if sha(val_graph / 'manifest.json') != config['val_manifest_hash']:
        p.error('Val graph differs from CE')

    vocab = parent['vocab']
    if digest(root / 'datasets/coco/dataset_coco.json') != vocab['source_sha256']:
        p.error('Caption source differs from CE')
    unk_id = vocab['tokens'].index('<unk>')
    max_tokens = parent_args['max_words'] + 1
    val = CaptionDataset(root, val_graph, 'val', vocab, parent_args['max_words'], a.val_max_images)
    state = parent['model']
    model = GRSF(ModelConfig(**config['model']), len(vocab['tokens']),
                 state['objects.weight'], state['predicates.weight']).to(device)
    model.load_state_dict(state)
    if config.get("frozen_gnn_sha256"):
        from gnn_pretrain import freeze_graph
        freeze_graph(model)
    del state
    train = CaptionDataset(root, train_graph, 'train', vocab, parent_args['max_words'], a.max_images)
    train.use_one_caption_per_image(seed)
    if len(train) < 2 or len(val.rows) < 2:
        p.error('SCST needs at least two training images and two validation images')
    print(f'Building CIDEr-D reward from {len(train)} training images', flush=True)
    reward = CiderReward(train.rows)
    scorer = CaptionScorer(references(root, val.rows))
    config = dict(config, args=dict(parent_args, root=str(root), train_graph=str(train_graph),
                  val_graph=str(val_graph), batch_size=a.batch_size, accumulation=a.accumulation,
                  max_images=a.max_images, val_max_images=a.val_max_images, lr=a.lr,
                  scheduler='none', schedule_epochs=None, label_smoothing=None,
                  val_num_beams=1, val_length_penalty=0.),
                  scheduler='none', scorer=scorer_metadata(), torch_version=str(torch.__version__),
                  scst=dict(ce_sha256=digest(ce), ce_epoch=parent['epoch'] + 1,
                            reward='CIDEr-D / Karpathy tokens / fixed train document frequency',
                            ce_anchor=a.ce_anchor, ending_penalty=1., rollout_blocks_unk=True,
                            workers=a.workers, device=str(device), patience=a.patience))
    config['source_hashes'] = {
        str(path.relative_to(Path(__file__).resolve().parent)): sha(path)
        for path in [Path(__file__).resolve(), Path(__file__).resolve().with_name('grsf_scst_reward.py'),
                     Path(__file__).resolve().with_name('export_clean_captions.py'),
                     *( [Path(__file__).resolve().with_name('gnn_pretrain.py')] if config.get('frozen_gnn_sha256') else [] ),
                     *sorted(Path(__file__).resolve().parent.glob('grsf/*.py')),
                     *sorted(Path(__file__).resolve().parent.glob('grsf_eval/*.py'))]
    }
    del parent
    torch.manual_seed(seed)
    model.eval()
    opt = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad), lr=a.lr)
    early = EarlyStopping(a.patience)
    shuffle_rng = torch.Generator()
    sampler = RandomSampler(train, generator=shuffle_rng)
    loader = DataLoader(train, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers,
                        persistent_workers=a.workers > 0, collate_fn=collate,
                        pin_memory=device.type == 'cuda',
                        generator=torch.Generator().manual_seed(seed))

    def validate_and_save(epoch, metrics):
        preds = generate(model, val, vocab, device, 1, 0., max_tokens, a.batch_size)
        scores, _ = scorer.score(preds, 'cider')
        cider = scores['CIDEr']
        improved = cider > early.best
        early.update(cider)
        record = dict(epoch=epoch, val_CIDEr=cider, best_val_CIDEr=early.best,
                      val_captions_with_unk=sum('<unk>' in p['caption'].split() for p in preds),
                      val_captions_bad_ending=sum(bad_ending(p['caption'].split()) for p in preds),
                      stopped_early=early.stopped, **metrics)
        checkpoint = dict(model=model.state_dict(), optimizer=opt.state_dict(),
                          config=config, vocab=vocab, epoch=epoch - 1,
                          training_budget_epochs=a.epochs, best_val_cider=early.best,
                          early_stopping=early.state_dict(), rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
        write_json(run / 'validation' / f'epoch_{epoch:03d}.json', record)
        if improved:
            save(run / 'best_val_cider.pt', checkpoint)
        save(run / 'last.pt', checkpoint)
        print(record, flush=True)

    start = 1
    if a.resume:
        ck = load_pt(run / 'last.pt')
        if not resume_config_matches(ck['config'], config):
            p.error('SCST settings, source, or CE checkpoint differ from the saved run')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        early.load_state_dict(ck['early_stopping'])
        torch.set_rng_state(ck['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
        start = ck['epoch'] + 2
        del ck
    else:
        run.mkdir(parents=True)
        write_json(run / 'config.json', config)
        validate_and_save(0, {})
    for epoch in range(start, a.epochs + 1):
        if early.stopped:
            break
        # Separate epoch seed makes shuffling reproducible across a resume,
        # regardless of persistent worker initialization.
        shuffle_rng.manual_seed(seed + epoch)
        train.set_epoch(epoch)
        t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        group_size = samples = 0
        reward_sum = loss_sum = ce_sum = 0.
        for step, batch in enumerate(loader, 1):
            batch = to_device(batch, device)
            loss, advantage, ce = scst_loss(model, batch, reward, vocab, max_tokens,
                                            unk_id, a.ce_anchor)
            loss.backward()
            count = len(batch['image_id'])
            group_size += count
            samples += count
            ce_sum += ce * count
            reward_sum += advantage
            loss_sum += loss.item()
            if step % a.accumulation == 0 or step == len(loader):
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.div_(group_size)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                group_size = 0
            if step % 20 == 0 or step == len(loader):
                print(f'epoch={epoch} batch={step}/{len(loader)} '
                      f'advantage={reward_sum / samples:.4f}', flush=True)
        validate_and_save(epoch, dict(train_loss=loss_sum / samples,
                                     train_ce=ce_sum / samples if a.ce_anchor else None,
                                     mean_advantage=reward_sum / samples,
                                     train_seconds=time.monotonic() - t0))
    print(f'Selected by val CIDEr: {run / "best_val_cider.pt"}', flush=True)


if __name__ == '__main__':
    main()
