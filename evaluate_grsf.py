"""Generate captions and evaluate val/test with explicit, recorded decoding policy."""
import argparse
from pathlib import Path
from grsf_eval.runtime import load_evaluation,generate,references,write_json,sha
from grsf_eval.metrics import CaptionScorer,scorer_metadata

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--graph-dir',type=Path)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--max-images',type=int,default=0)
    p.add_argument('--num-beams',type=int,default=2)
    p.add_argument('--length-penalty',type=float,default=.8)
    p.add_argument('--max-tokens',type=int,default=31)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--device',default='cuda')
    p.add_argument('--metrics',choices=['cider','core','full'],default='full')
    a=p.parse_args()
    if a.max_images<0:p.error('max-images must be >=0')
    if a.out_dir.exists():raise FileExistsError('Use a new output directory: '+str(a.out_dir))
    model,ds,ck,gd=load_evaluation(a.root,a.checkpoint,a.split,a.graph_dir,a.max_images,a.device)
    scorer=CaptionScorer(references(a.root,ds.rows));env=scorer_metadata()
    protocol=dict(split=a.split,num_images=len(ds.rows),subset=a.max_images>0,checkpoint_sha256=sha(a.checkpoint),
        graph_manifest_sha256=sha(gd/'manifest.json'),source_sha256=ck['vocab']['source_sha256'],
        decoding=dict(beams=a.num_beams,alpha=a.length_penalty,max_tokens=a.max_tokens,
            score='sum_logp/length**alpha',length='generated tokens including EOS, excluding BOS'),
        metrics_profile=a.metrics,scorer=env,reference_text='Karpathy raw; fallback joined tokens',
        checkpoint_selection=ck['config']['checkpoint_metric'],
        variant=ck['config']['args']['variant'],seed=ck['config']['args']['seed'],
        image_ids=[r['image_id'] for r in ds.rows],
        training_budget_epochs=ck.get('training_budget_epochs'),
        training_policy={k:ck['config']['args'].get(k) for k in ('batch_size','accumulation','max_images','val_max_images','lr','label_smoothing','scheduler','schedule_epochs','val_num_beams','val_length_penalty')},
        model_policy={k:ck['config']['model'].get(k) for k in ('hidden_dim','heads','decoder_layers','dropout','max_positions','bottleneck')},
        train_manifest_hash=ck['config']['train_manifest_hash'],val_manifest_hash=ck['config']['val_manifest_hash'],
        source_hashes=ck['config']['source_hashes'],trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    a.out_dir.mkdir(parents=True)
    write_json(a.out_dir/'protocol.json',protocol)
    write_json(a.out_dir/'references.json',scorer.refs)
    preds=generate(model,ds,ck['vocab'],a.device,a.num_beams,a.length_penalty,a.max_tokens,a.batch_size)
    write_json(a.out_dir/'predictions.json',preds)
    metrics,per=scorer.score(preds,a.metrics)
    write_json(a.out_dir/'metrics.json',dict(metrics=metrics,protocol=protocol))
    write_json(a.out_dir/'per_image.json',per)
    print(metrics)
if __name__=='__main__':main()
