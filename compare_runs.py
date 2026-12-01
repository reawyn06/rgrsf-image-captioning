"""Paired image bootstrap for fixed scorer outputs; does not recompute CIDEr document frequencies."""
import argparse
import json
from pathlib import Path
import numpy as np
from grsf_eval.runtime import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--left',type=Path,required=True);p.add_argument('--right',type=Path,required=True)
    p.add_argument('--metric',choices=['CIDEr','ROUGE_L','SPICE'],default='CIDEr');p.add_argument('--samples',type=int,default=2000)
    p.add_argument('--seed',type=int,default=49);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.samples<100:p.error('Use at least 100 bootstrap draws')
    if a.out.exists():raise FileExistsError(a.out)
    left=json.loads((a.left/'per_image.json').read_text());right=json.loads((a.right/'per_image.json').read_text())
    lp=json.loads((a.left/'protocol.json').read_text());rp=json.loads((a.right/'protocol.json').read_text())
    for key in ('split','image_ids','seed','scorer','decoding','source_sha256','model_policy','training_policy','training_budget_epochs'):
        if lp.get(key)!=rp.get(key):raise ValueError('Incompatible paired runs: '+key)
    if set(left)!=set(right):raise ValueError('Image IDs differ')
    delta=np.array([right[i][a.metric]-left[i][a.metric] for i in sorted(left)])
    if not len(delta) or not np.isfinite(delta).all():raise ValueError('Invalid per-image scores')
    rng=np.random.default_rng(a.seed);means=[float(rng.choice(delta,len(delta),replace=True).mean()) for _ in range(a.samples)]
    write_json(a.out,dict(metric=a.metric,right_minus_left=float(delta.mean()),percentile95=np.quantile(means,[.025,.975]).tolist(),
        images=len(delta),samples=a.samples,seed=a.seed,note='Conditional on this pair of trained checkpoints and fixed per-image scores; does not replace variation across training seeds. CIDEr DF is held fixed.'))
    print(a.out)
if __name__=='__main__':main()
