"""Plan or sequentially execute reproducible seed/variant experiments on one GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from grsf_eval.runtime import write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--variants',nargs='+',choices=['A00','A10','A01','A11','B0','B1','B2','B3','B4'],default=['A00','A10','A01','A11','B0','B1','B2','B3'])
    p.add_argument('--seeds',nargs='+',type=int,default=[49,206,1404]);p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--patience',type=int,default=5);p.add_argument('--min-delta',type=float,default=0.)
    p.add_argument('--batch-size',type=int,default=2);p.add_argument('--accumulation',type=int,default=8)
    p.add_argument('--max-images',type=int,default=0);p.add_argument('--val-max-images',type=int,default=0)
    p.add_argument('--stage',choices=['train','evaluate','both'],default='train');p.add_argument('--eval-split',choices=['val','test'],default='val')
    p.add_argument('--metrics',choices=['cider','core','full'],default='full');p.add_argument('--num-beams',type=int,default=2)
    p.add_argument('--length-penalty',type=float,default=.8);p.add_argument('--device',default='cuda')
    p.add_argument('--output-root',type=Path,default=Path('experiments/v2_complete'));p.add_argument('--execute',action='store_true')
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    root=a.root.resolve();base=a.output_root if a.output_root.is_absolute() else root/a.output_root;base.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for variant in dict.fromkeys(a.variants):
        for seed in dict.fromkeys(a.seeds):
            tag=f'{variant}_seed{seed}';run=base/'runs'/tag
            if a.stage in ('train','both'):
                cmd=[sys.executable,str(root/'train_grsf.py'),'--root',str(root),'--variant',variant,'--seed',str(seed),
                     '--epochs',str(a.epochs),'--patience',str(a.patience),'--min-delta',str(a.min_delta),'--batch-size',str(a.batch_size),'--accumulation',str(a.accumulation),
                     '--max-images',str(a.max_images),'--val-max-images',str(a.val_max_images),'--run-dir',str(run),'--device',a.device]
                if a.resume and (run/'last.pt').exists():cmd+=['--resume']
                jobs.append(dict(name=tag+'_train',command=cmd))
            if a.stage in ('evaluate','both'):
                jobs.append(dict(name=tag+'_eval',command=[sys.executable,str(root/'evaluate_grsf.py'),'--root',str(root),
                    '--checkpoint',str(run/'best_val_cider.pt'),'--split',a.eval_split,'--metrics',a.metrics,
                    '--num-beams',str(a.num_beams),'--length-penalty',str(a.length_penalty),'--out-dir',str(base/'results'/f'{tag}_{a.eval_split}'),'--device',a.device]))
    plan=base/('plan_'+a.stage+'.json');write_json(plan,jobs)
    for job in jobs:
        print(subprocess.list2cmdline(job['command']),flush=True)
        if a.execute:
            with (base/(job['name']+'.log')).open('a',encoding='utf-8') as log:
                r=subprocess.run(job['command'],cwd=root,stdout=log,stderr=subprocess.STDOUT)
            if r.returncode:raise RuntimeError(f"Job failed: {job['name']}; inspect log before resuming")
    print('Executed' if a.execute else 'Plan only; add --execute to run',len(jobs),'jobs;',plan)
if __name__=='__main__':main()
