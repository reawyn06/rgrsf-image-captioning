"""Portable inference checkpoint: weights/vocab/provenance, without optimizer or COCO paths."""
import argparse
from pathlib import Path
import torch
from grsf.data import load_pt
from grsf_eval.runtime import write_json,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    if a.out_dir.exists():raise FileExistsError(a.out_dir)
    ck=load_pt(a.checkpoint)
    if 'provenance' not in ck['config']:raise ValueError('Requires complete trainer checkpoint with extraction provenance')
    payload={k:ck[k] for k in ('model','vocab','config','epoch')}
    a.out_dir.mkdir(parents=True);torch.save(payload,a.out_dir/'model.pt')
    write_json(a.out_dir/'deployment.json',dict(schema='grsf_deploy_v2',source_checkpoint_sha256=sha(a.checkpoint),
        model_sha256=sha(a.out_dir/'model.pt'),model_config=ck['config']['model'],
        provenance=ck['config']['provenance'],external_assets=['RelTR source + trusted checkpoint matching SHA','CLIP checkpoint + processor/tokenizer'],
        commands=['python infer_image.py --checkpoint DEPLOY/model.pt --image IMAGE.png --out-dir RESULT']))
    print(a.out_dir)
if __name__=='__main__':main()
