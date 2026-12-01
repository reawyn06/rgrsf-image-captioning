"""Karpathy captions, strict v2 cache loading, and disconnected packed graphs."""
import json
import hashlib
from .caption_sampling import caption_index
from collections import Counter
from pathlib import Path
import torch
from torch.utils.data import Dataset

SPECIAL = ['<pad>', '<bos>', '<eos>', '<unk>']

def read_captions(path):
    splits = {k: [] for k in ('train', 'val', 'test')}
    seen = set()
    for im in json.loads(Path(path).read_text(encoding='utf-8'))['images']:
        split = 'train' if im['split'] == 'restval' else im['split']
        if split not in splits:
            continue
        iid = int(im['cocoid'])
        if iid in seen:
            raise ValueError(f'Duplicate image ID across splits: {iid}')
        seen.add(iid)
        captions = [s['tokens'] for s in im['sentences']]
        if not captions or any(not isinstance(t, str) for c in captions for t in c):
            raise ValueError(f'Invalid captions: {iid}')
        splits[split].append(dict(image_id=iid, captions=captions))
    return {s: sorted(rows, key=lambda x: x['image_id']) for s, rows in splits.items()}

def build_vocab(path, min_count=5):
    counts = Counter(t for im in read_captions(path)['train'] for c in im['captions'] for t in c)
    words = SPECIAL + sorted(t for t, n in counts.items() if n >= min_count and t not in SPECIAL)
    return dict(tokens=words, min_count=min_count, tokenizer='karpathy_pretokenized_v1',
                source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())

def load_pt(path):
    return torch.load(path, map_location='cpu', weights_only=True)

class CaptionDataset(Dataset):
    def __init__(self, root, graph_dir, split, vocab, max_words=30, max_images=0, region_dir=None):
        self.root = Path(root)
        self.graph_dir = Path(graph_dir)
        self.manifest = json.loads((self.graph_dir/'manifest.json').read_text())
        if self.manifest['config']['schema_version'] != 'grsf_v2':
            raise ValueError('Expected graph schema grsf_v2')
        if self.graph_dir.name != split:
            raise ValueError(f'Graph directory must end in {split}')
        self.fingerprint = hashlib.sha256(json.dumps(self.manifest['config'], sort_keys=True, ensure_ascii=True).encode()).hexdigest()
        items = {int(x['image_id']): x for x in self.manifest['items']}
        rows = read_captions(self.root/'datasets/coco/dataset_coco.json')[split]
        if max_images:
            rows = rows[:max_images]
        missing = [r['image_id'] for r in rows if r['image_id'] not in items]
        if missing:
            raise ValueError(f'Graph manifest missing IDs: {missing[:5]}')
        self.rows, self.items = rows, items
        self.word_to_id = {w: i for i, w in enumerate(vocab['tokens'])}
        self.max_words = max_words
        self.region_dir=Path(region_dir) if region_dir is not None else None
        if self.region_dir is not None:
            if not self.region_dir.is_absolute():self.region_dir=self.root/self.region_dir
            self.region_manifest=json.loads((self.region_dir/'manifest.json').read_text())
            cfg=self.region_manifest['config']
            if cfg['graph_fingerprint']!=self.fingerprint:raise ValueError('Region scores belong to a different graph')
            self.region_fingerprint=hashlib.sha256(json.dumps(cfg,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
        self.samples = [(i, j) for i, r in enumerate(rows) for j in range(len(r['captions']))]

    def use_one_caption_per_image(self, seed):
        self.caption_seed = seed
        self.caption_epoch = torch.zeros((), dtype=torch.long).share_memory_()
        self.samples = [(i, 0) for i in range(len(self.rows))]

    def set_epoch(self, epoch):
        if hasattr(self, 'caption_epoch'):self.caption_epoch.fill_(epoch)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        i, j = self.samples[index]
        row = self.rows[i]; iid = row['image_id']; item = self.items[iid]
        if hasattr(self, 'caption_epoch'):
            j=caption_index(self.caption_seed,int(self.caption_epoch),iid,len(row['captions']))
        g = load_pt(self.graph_dir/f'{iid:012d}.pt')
        if g['image_id'] != iid or g['schema_version'] != 'grsf_v2' or g['metadata']['fingerprint'] != self.fingerprint:
            raise ValueError(f'Graph identity mismatch: {iid}')
        if g['metadata']['folder'] != item['folder']:
            raise ValueError(f'Physical folder mismatch: {iid}')
        base = self.root/'features/visual_clip'/item['folder']
        # Accept both naming conventions, but refuse an ambiguous duplicate.
        candidates = list(dict.fromkeys([base/f'{iid}.pt', base/f'{iid:012d}.pt']))
        found = [p for p in candidates if p.is_file()]
        if len(found) != 1:
            raise ValueError(f'Expected exactly one visual cache for {iid}: {found}')
        visual = load_pt(found[0]).float()
        validate_graph(g, visual)
        if self.region_dir is not None:
            rec=load_pt(self.region_dir/f'{iid:012d}.pt')
            if rec['image_id']!=iid or rec['fingerprint']!=self.region_fingerprint:
                raise ValueError('Region score identity mismatch')
            from grsf_extract.core import file_hash
            if rec['graph_sha256']!=file_hash(self.graph_dir/f'{iid:012d}.pt'):raise ValueError('Region scores stale')
            sim=rec['similarities']
            if sim.shape!=g['predicate_label_id'].shape or not torch.isfinite(sim).all() or (sim.abs()>1.0001).any():
                raise ValueError('Invalid region similarities')
            g['region_similarity']=sim.float()
        tokens = row['captions'][j][:self.max_words]
        caption = torch.tensor([1]+[self.word_to_id.get(t, 3) for t in tokens]+[2])
        return dict(visual=visual, graph=g, caption=caption, image_id=iid)

def validate_graph(g, visual):
    m, n = len(g['entity_label_id']), len(g['predicate_label_id'])
    shapes = {'entity_bbox_original': (m,4), 'entity_patch_overlap': (m,196),
              'entity_region_valid': (m,), 'edge_index': (2,n)}
    if visual.shape != (196,768) or not torch.isfinite(visual).all():
        raise ValueError(f"Bad visual tensor: {g['image_id']}")
    for k, shape in shapes.items():
        if tuple(g[k].shape) != shape or not torch.isfinite(g[k]).all():
            raise ValueError(f"Bad {k}: {g['image_id']}")
    for k in ('entity_label_id', 'predicate_label_id', 'edge_index'):
        if g[k].dtype != torch.long:
            raise ValueError(f'Expected int64 {k}')
    if n and (g['edge_index'].min() < 0 or g['edge_index'].max() >= m):
        raise ValueError('Edge index out of range')
    b = g['entity_bbox_original']; mask = g['entity_patch_overlap']
    if (b < 0).any() or (b > 1).any() or (b[:,2:] <= b[:,:2]).any():
        raise ValueError('Invalid original bbox')
    if (mask < 0).any() or (mask > 1).any():
        raise ValueError('Invalid overlap mask')
    if not torch.equal(mask.sum(-1) > 0, g['entity_region_valid'].bool()):
        raise ValueError('Region validity mismatch')
    for key, upper in [('entity_label_id', 150), ('predicate_label_id', 50)]:
        x = g[key]
        if x.numel() and ((x < 1).any() or (x > upper).any()):
            raise ValueError(f'Label out of range: {key}')

def collate(samples):
    keys = ['entity_label_id','entity_bbox_original','entity_patch_overlap','entity_region_valid','predicate_label_id']
    if all('region_similarity' in s['graph'] for s in samples):keys += ['region_similarity','triplet_confidence']
    elif any('region_similarity' in s['graph'] for s in samples):raise ValueError('Mixed region score availability')
    out = {k: torch.cat([s['graph'][k] for s in samples]) for k in keys}
    node_ptr, edge_ptr, edges, graph_ids = [0], [0], [], []
    for i, s in enumerate(samples):
        g = s['graph']; m = len(g['entity_label_id']); n = len(g['predicate_label_id'])
        edges.append(g['edge_index'] + node_ptr[-1])
        graph_ids.extend([i]*m)
        node_ptr.append(node_ptr[-1]+m); edge_ptr.append(edge_ptr[-1]+n)
    out.update(visual=torch.stack([s['visual'] for s in samples]),
        edge_index=torch.cat(edges, dim=1), node_ptr=torch.tensor(node_ptr),
        edge_ptr=torch.tensor(edge_ptr), graph_id=torch.tensor(graph_ids, dtype=torch.long),
        caption=torch.nn.utils.rnn.pad_sequence([s['caption'] for s in samples], batch_first=True),
        image_id=torch.tensor([s['image_id'] for s in samples]))
    return out

def to_device(batch, device):
    # Keep pointers as Python-readable CPU tensors; graph operations use device tensors.
    return {k: v if k in ('node_ptr','edge_ptr','image_id') else v.to(device) for k,v in batch.items()}

def resolve_graph(root, split, explicit=None):
    root=Path(root)
    if explicit is not None:
        return Path(explicit) if Path(explicit).is_absolute() else root/explicit
    expected={r['image_id'] for r in read_captions(root/'datasets/coco/dataset_coco.json')[split]}
    candidates=[]
    for mp in (root/'features/graph_v2').glob(f'*/{split}/manifest.json'):
        manifest=json.loads(mp.read_text())
        if {int(x['image_id']) for x in manifest['items']} != expected: continue
        summary=mp.parent/'summary.json'
        if not summary.exists() or json.loads(summary.read_text())['images'] != len(expected): continue
        if all((mp.parent/f'{i:012d}.pt').is_file() for i in expected): candidates.append(mp.parent)
    if len(candidates)!=1:
        raise ValueError(f'Need one complete {split} graph cache; found {candidates}. '
                         f'Finish graph extraction or set --{split}-graph explicitly.')
    return candidates[0]

def raw_config(root, graph_manifest):
    fingerprint=graph_manifest['config']['raw_fingerprint']
    for p in (Path(root)/'data/reltr_v2').glob('*/*/manifest.json'):
        manifest=json.loads(p.read_text())
        actual=hashlib.sha256(json.dumps(manifest,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
        if actual==fingerprint:return manifest['config']
    raise ValueError('Cannot find original RelTR manifest matching graph fingerprint')


def resolve_region(root,graph_dir):
    graph=json.loads((Path(graph_dir)/'manifest.json').read_text())
    fp=hashlib.sha256(json.dumps(graph['config'],sort_keys=True,ensure_ascii=True).encode()).hexdigest()
    candidates=[]
    for mp in (Path(root)/'features/region_validation_v2').glob(f'*/{Path(graph_dir).name}/manifest.json'):
        m=json.loads(mp.read_text())
        if m['config']['graph_fingerprint']==fp and (mp.parent/'summary.json').exists():candidates.append(mp.parent)
    if len(candidates)!=1:raise ValueError(f'Need exactly one region score cache for this graph, found {candidates}')
    return candidates[0]
