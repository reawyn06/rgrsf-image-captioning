"""Aggregate compatible evaluation files; report sample SD, paired ablations and interaction."""
import argparse
import csv
import glob
import json
from pathlib import Path
import statistics
from grsf_eval.runtime import write_json

POLICY=('split','num_images','subset','image_ids','source_sha256','graph_manifest_sha256','decoding','metrics_profile','scorer',
        'checkpoint_selection','training_budget_epochs','training_policy','model_policy','train_manifest_hash','val_manifest_hash','source_hashes')
def summarize(paths):
    records=[json.loads(Path(p).read_text(encoding='utf-8')) for p in paths]
    if not records:raise ValueError('No result files')
    reference=records[0]['protocol'];groups={};seen=set()
    for rec in records:
        protocol=rec['protocol']
        for key in POLICY:
            if key not in protocol:raise ValueError('Result lacks complete protocol key '+key)
            if protocol[key]!=reference[key]:raise ValueError('Incompatible evaluation protocol: '+key)
        variant=protocol['variant'];seed=protocol['seed']
        if (variant,seed) in seen:raise ValueError('Duplicate variant/seed; do not count repeats as independent runs')
        seen.add((variant,seed));groups.setdefault(variant,{})[seed]=rec['metrics']
    metric_keys=set(records[0]['metrics'])
    if any(set(r['metrics'])!=metric_keys for r in records):raise ValueError('Metric columns differ')
    per_seed=[]
    rows=[]
    for variant,byseed in sorted(groups.items()):
        for seed,metrics in sorted(byseed.items()):
            per_seed.append(dict(variant=variant,seed=seed,**{key:metrics[key] for key in sorted(metric_keys)}))
        for metric in sorted(metric_keys):
            vals=[m[metric] for m in byseed.values()]
            rows.append(dict(variant=variant,metric=metric,n=len(vals),mean=statistics.mean(vals),
                             sample_sd=statistics.stdev(vals) if len(vals)>1 else None,seeds=sorted(byseed)))
    effects=[]
    for hi,lo in [('A10','A00'),('A11','A01'),('A01','A00'),('A11','A10')]:
        if hi not in groups or lo not in groups:continue
        if set(groups[hi])!=set(groups[lo]):raise ValueError('Ablation requires identical seed sets')
        for metric in sorted(metric_keys):
            vals=[groups[hi][s][metric]-groups[lo][s][metric] for s in groups[hi]]
            effects.append(dict(comparison=f'{hi}-{lo}',metric=metric,n=len(vals),mean=statistics.mean(vals),sample_sd=statistics.stdev(vals) if len(vals)>1 else None))
    if all(k in groups for k in ('A00','A10','A01','A11')):
        seeds=set(groups['A00'])
        if any(set(groups[k])!=seeds for k in ('A10','A01','A11')):raise ValueError('Interaction requires paired seeds')
        for metric in sorted(metric_keys):
            vals=[groups['A11'][s][metric]-groups['A10'][s][metric]-groups['A01'][s][metric]+groups['A00'][s][metric] for s in seeds]
            effects.append(dict(comparison='(A11-A10)-(A01-A00)',metric=metric,n=len(vals),mean=statistics.mean(vals),sample_sd=statistics.stdev(vals) if len(vals)>1 else None))
    return dict(summary=rows,per_seed=per_seed,paired_effects=effects,protocol=reference,note='Paired metric differences are descriptive, not a significance test. SD undefined for n=1.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',nargs='+',required=True);p.add_argument('--out-dir',type=Path,required=True);a=p.parse_args()
    paths=sorted({p for pattern in a.inputs for p in glob.glob(pattern,recursive=True)})
    result=summarize(paths)
    if a.out_dir.exists():raise FileExistsError(a.out_dir)
    a.out_dir.mkdir(parents=True);write_json(a.out_dir/'summary.json',result)
    with (a.out_dir/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['variant','metric','n','mean','sample_sd','seeds']);writer.writeheader();writer.writerows(result['summary'])
    with (a.out_dir/'per_seed.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=result['per_seed'][0].keys());writer.writeheader();writer.writerows(result['per_seed'])
    lines=['# GRSF: tổng hợp thực nghiệm','','| Cấu hình | Metric | n | Mean | Sample SD |','|---|---|---:|---:|---:|']
    for r in result['summary']:
        sd=f"{r['sample_sd']:.6f}" if r['sample_sd'] is not None else '—'
        lines.append(f"| {r['variant']} | {r['metric']} | {r['n']} | {r['mean']:.6f} | {sd} |")
    lines+=['','Hiệu số ablation là thống kê mô tả; không mặc định có ý nghĩa thống kê.']
    (a.out_dir/'summary.md').write_text('\n'.join(lines),encoding='utf-8');print(a.out_dir)
if __name__=='__main__':main()
