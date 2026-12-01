"""Validation-only decoding grid; never reads test captions or test graphs."""
import argparse
from pathlib import Path
from grsf_eval.runtime import load_evaluation,generate,references,write_json,sha
from grsf_eval.metrics import CaptionScorer,scorer_metadata

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--val-graph',type=Path)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--max-images',type=int,default=300)
    p.add_argument('--beams',type=int,nargs='+',default=[2,4,6])
    p.add_argument('--length-penalties',type=float,nargs='+',default=[.6,.8,1.,1.2])
    p.add_argument('--max-tokens',type=int,default=31)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if a.max_images<0 or min(a.beams)<1 or min(a.length_penalties)<0:p.error('Invalid tuning values')
    if a.out_dir.exists():raise FileExistsError(a.out_dir)
    model,ds,ck,gd=load_evaluation(a.root,a.checkpoint,'val',a.val_graph,a.max_images,a.device)
    scorer=CaptionScorer(references(a.root,ds.rows));env=scorer_metadata()
    a.out_dir.mkdir(parents=True)
    write_json(a.out_dir/'references.json',scorer.refs)
    protocol=dict(split='val',num_images=len(ds.rows),subset=a.max_images>0,
        image_ids=[r['image_id'] for r in ds.rows],sample_policy='ascending image ID',
        checkpoint_sha256=sha(a.checkpoint),graph_manifest_sha256=sha(gd/'manifest.json'),scorer=env,
        max_tokens=a.max_tokens,score='sum_logp/length**alpha',length='includes EOS, excludes BOS')
    write_json(a.out_dir/'protocol.json',protocol);results=[]
    for beam in sorted(set(a.beams)):
        for alpha in sorted(set(a.length_penalties)):
            preds=generate(model,ds,ck['vocab'],a.device,beam,alpha,a.max_tokens,a.batch_size)
            name=f'beam{beam}_alpha{alpha:g}'
            write_json(a.out_dir/(name+'_predictions.json'),preds)
            metrics,_=scorer.score(preds,'cider')
            row=dict(num_beams=beam,length_penalty=alpha,**metrics);results.append(row)
            write_json(a.out_dir/'grid.json',results);print(row,flush=True)
    # Stable tie rule: smaller beam, then smaller alpha.
    best=max(results,key=lambda r:(r['CIDEr'],-r['num_beams'],-r['length_penalty']))
    write_json(a.out_dir/'selected_decoding.json',dict(selected=best,protocol=protocol))
    print('Validation-selected decoding:',best)
if __name__=='__main__':main()
