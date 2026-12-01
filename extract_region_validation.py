"""Optional CLIP region similarity cache, separate from core A00-A11 features."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from grsf_extract.core import digest,file_hash,atomic_json
from grsf.extractors import ClipExtractor
from grsf.data import load_pt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--graph-dir',type=Path,required=True)
    p.add_argument('--model',default='openai/clip-vit-base-patch16');p.add_argument('--revision')
    p.add_argument('--device',default='cuda');a=p.parse_args()
    gd=a.graph_dir if a.graph_dir.is_absolute() else a.root/a.graph_dir
    manifest=json.loads((gd/'manifest.json').read_text());fingerprint=digest(manifest['config'])
    encoder=ClipExtractor(a.model,a.revision,a.device)
    config=dict(schema='region_similarity_v2',graph_fingerprint=fingerprint,encoder=encoder.metadata,
        extractor_hash=file_hash(Path(__file__).parent/'grsf/extractors.py'))
    out=a.root/'features/region_validation_v2'/digest(config)[:16]/gd.name;out.mkdir(parents=True,exist_ok=True)
    mp=out/'manifest.json';target=dict(config=config,items=manifest['items'])
    if mp.exists() and json.loads(mp.read_text())!=target:raise ValueError('Region cache manifest mismatch')
    atomic_json(mp,target)
    for i,item in enumerate(manifest['items']):
        iid=item['image_id'];dst=out/f'{iid:012d}.pt'
        if dst.exists():
            if load_pt(dst)['fingerprint']!=digest(config):raise ValueError(f'Invalid existing cache {dst}')
            continue
        gp=gd/f'{iid:012d}.pt';g=load_pt(gp)
        with Image.open(a.root/'datasets/coco/images'/item['folder']/item['filename']) as src:image=src.convert('RGB')
        scores=encoder.similarities(image,g)
        tmp=dst.with_suffix('.tmp');torch.save(dict(image_id=iid,similarities=scores,
            graph_sha256=file_hash(gp),fingerprint=digest(config)),tmp);tmp.replace(dst)
        if (i+1)%100==0:print(i+1,'/',len(manifest['items']),flush=True)
    atomic_json(out/'summary.json',dict(images=len(manifest['items'])));print(out)
if __name__=='__main__':main()
