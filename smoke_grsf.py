"""One real batch forward/backward; no optimizer update and no checkpoint."""
import argparse
import json
from pathlib import Path
import torch
from grsf.data import CaptionDataset,collate,to_device,load_pt
from grsf.model import GRSF,ModelConfig

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--graph-dir',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--hidden-dim',type=int,default=768)
    a=p.parse_args();torch.set_num_threads(2)
    root=a.root.resolve();gd=a.graph_dir if a.graph_dir.is_absolute() else root/a.graph_dir
    manifest=json.loads((gd/'manifest.json').read_text());vocab=json.loads((root/'data/caption_vocab_v2.json').read_text(encoding='utf-8'))
    labels=load_pt(root/'features/reltr_label_clip_vocab_v2.pt')
    if manifest['labels_hash'] != labels['metadata']['labels_hash']:raise ValueError('Label mapping mismatch')
    ds=CaptionDataset(root,gd,gd.name,vocab,max_images=len(manifest['items']))
    if len(ds.rows)<1:raise ValueError('No images')
    # Choose different images, not different references for the same image.
    chosen=[0]
    if len(ds.rows)>1:chosen.append(len(ds.rows[0]['captions']))
    b=to_device(collate([ds[i] for i in chosen]),a.device)
    model=GRSF(ModelConfig(hidden_dim=a.hidden_dim),len(vocab['tokens']),labels['object_embeddings'],labels['predicate_embeddings']).to(a.device)
    logits=model(b,b['caption'][:,:-1]);target=b['caption'][:,1:]
    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),ignore_index=0)
    loss.backward()
    if not torch.isfinite(loss) or any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
        raise FloatingPointError('Nonfinite loss/gradient')
    print('PASS real batch:',b['image_id'].tolist(),'loss=',loss.item(),'device=',a.device)
if __name__=='__main__':main()
