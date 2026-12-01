"""Recompute scores from saved predictions/references without GPU generation."""
import argparse
import json
from pathlib import Path
from grsf_eval.metrics import CaptionScorer,scorer_metadata
from grsf_eval.runtime import write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation-dir',type=Path,required=True)
    p.add_argument('--metrics',choices=['cider','core','full'],default='full')
    p.add_argument('--output-name',default='rescored')
    a=p.parse_args();d=a.evaluation_dir
    if Path(a.output_name).name!=a.output_name:p.error('output-name must be a simple filename stem')
    out=d/(a.output_name+'.json')
    if out.exists():raise FileExistsError(out)
    refs=json.loads((d/'references.json').read_text(encoding='utf-8'))
    preds=json.loads((d/'predictions.json').read_text(encoding='utf-8'))
    protocol=json.loads((d/'protocol.json').read_text(encoding='utf-8'))
    scorer=CaptionScorer(refs);metrics,per=scorer.score(preds,a.metrics)
    protocol.update(metrics_profile=a.metrics,scorer=scorer_metadata())
    write_json(out,dict(metrics=metrics,protocol=protocol,per_image=per));print(metrics)
if __name__=='__main__':main()
