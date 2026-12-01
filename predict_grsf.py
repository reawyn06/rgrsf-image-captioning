"""Greedy validation captions from cached features. This is not final metric evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from grsf.data import CaptionDataset,collate,to_device,load_pt
from grsf.model import GRSF,ModelConfig

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--val-graph',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--max-images',type=int,default=20)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if a.max_images<1:p.error('max-images must be positive')
    if a.out.exists():raise FileExistsError(a.out)
    ck=load_pt(a.checkpoint);state=ck['model'];vocab=ck['vocab'];c=ModelConfig(**ck['config']['model'])
    model=GRSF(c,len(vocab['tokens']),state['objects.weight'],state['predicates.weight']).to(a.device)
    model.load_state_dict(state);model.eval()
    gd=a.val_graph if a.val_graph.is_absolute() else a.root/a.val_graph
    manifest_hash=hashlib.sha256((gd/'manifest.json').read_bytes()).hexdigest()
    if manifest_hash != ck['config']['val_manifest_hash']:raise ValueError('Validation graph differs from training run')
    ds=CaptionDataset(a.root,gd,'val',vocab,max_images=a.max_images)
    preds=[];offset=0
    for row in ds.rows:
        b=to_device(collate([ds[offset]]),a.device);offset+=len(row['captions'])
        ids=model.generate(b,max_tokens=ck['config']['args']['max_words']+1)[0].tolist()[1:]
        words=[]
        for i in ids:
            if i==2:break
            if i not in (0,1):words.append(vocab['tokens'][i])
        preds.append(dict(image_id=row['image_id'],caption=' '.join(words)))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(preds,ensure_ascii=False,indent=2),encoding='utf-8')
    print(a.out,'images=',len(preds),'decoding=greedy')
if __name__=='__main__':main()
