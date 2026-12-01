"""Run from GRSF root. Per-image raw records, strict resume fingerprints."""
import argparse
import json
import sys
from pathlib import Path
from grsf_extract.core import LABELS, atomic_json, digest, file_hash, items_from_karpathy

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--checkpoint',type=Path,default=None)
    p.add_argument('--splits',nargs='+',choices=['train','val','test'],default=['train','val','test'])
    p.add_argument('--threshold',type=float,default=.25)
    p.add_argument('--top-k',type=int,default=30)
    p.add_argument('--limit',type=int,default=0,help='Per split; pilot output uses separate directory')
    p.add_argument('--device',default='cuda')
    a=p.parse_args();root=a.root.resolve()
    if not 0<a.threshold<1 or a.top_k<1 or a.limit<0:p.error('Invalid threshold/top-k/limit')
    repo=root/'RelTR';ckpt=a.checkpoint or repo/'ckpt/checkpoint0149.pth'
    karpathy=root/'datasets/coco/dataset_coco.json'
    for path in (repo,ckpt,karpathy):
        if not path.exists():raise FileNotFoundError(path)
    # Delay imports: --help and pure graph tests do not load model libraries.
    import torch
    import torchvision.transforms as T
    from PIL import Image
    sys.path.insert(0,str(repo))
    from models.backbone import Backbone,Joiner
    from models.position_encoding import PositionEmbeddingSine
    from models.transformer import Transformer
    from models.reltr import RelTR
    backbone=Joiner(Backbone('resnet50',False,False,False),PositionEmbeddingSine(128,normalize=True))
    backbone.num_channels=2048
    transformer=Transformer(d_model=256,dropout=.1,nhead=8,dim_feedforward=2048,
                            num_encoder_layers=6,num_decoder_layers=6,normalize_before=False,return_intermediate_dec=True)
    model=RelTR(backbone,transformer,num_classes=151,num_rel_classes=51,num_entities=100,num_triplets=200)
    # Checkpoint is user-owned trusted model; RelTR legacy checkpoints may include optimizer metadata.
    state=torch.load(ckpt,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'],strict=True);del state
    model.to(a.device).eval()
    transform=T.Compose([T.Resize(800),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    import torchvision
    import PIL
    cfg=dict(schema_version='reltr_raw_v2',checkpoint_hash=file_hash(ckpt),split_hash=file_hash(karpathy),
             threshold=a.threshold,top_k=a.top_k,limit=a.limit,labels_hash=digest(LABELS),
             exporter_hash=file_hash(__file__),torch_version=torch.__version__,torchvision_version=torchvision.__version__,
             pillow_version=PIL.__version__,reltr_model_hash=file_hash(repo/'models/reltr.py'),
             preprocess='RGB_no_exif_transpose_resize_shortest800_imagenet',score='product_sub_obj_rel',
             rank='score_desc_query_asc',device=a.device)
    base=root/'data/reltr_v2'/('full' if not a.limit else f'pilot_{a.limit}')
    for split in a.splits:
        out=base/split;out.mkdir(parents=True,exist_ok=True)
        manifest=out/'manifest.json';items=items_from_karpathy(karpathy,split,a.limit)
        target=dict(config=cfg,split=split,items=items)
        if manifest.exists():
            if json.loads(manifest.read_text())!=target:raise RuntimeError(f'Configuration mismatch: {manifest}; use a fresh output directory')
        else:atomic_json(manifest,target)
        fingerprint=digest(target);written=skipped=0
        for im in items:
            dst=out/f"{im['image_id']:012d}.json"
            if dst.exists():
                record=json.loads(dst.read_text())
                if record.get('fingerprint')!=fingerprint or record.get('image_id')!=im['image_id']:
                    raise RuntimeError(f'Invalid resume record {dst}')
                skipped+=1;continue
            image_path=root/'datasets/coco/images'/im['folder']/im['filename']
            with Image.open(image_path) as src:
                # Match legacy CLIP conventions; don't transpose EXIF in only one branch.
                image=src.convert('RGB');width,height=image.size
            with torch.inference_mode():
                result=model(transform(image).unsqueeze(0).to(a.device))
            probs=[result[k].softmax(-1)[0,:,:-1] for k in ('sub_logits','obj_logits','rel_logits')]
            maxima=[x.max(-1) for x in probs]
            if [x.shape[-1] for x in probs]!=[151,151,51]:raise RuntimeError('Unexpected detector class dimensions')
            sv,si=maxima[0];ov,oi=maxima[1];rv,ri=maxima[2]
            keep=(sv>a.threshold)&(ov>a.threshold)&(rv>a.threshold)&(si>0)&(oi>0)&(ri>0)
            scores=sv*ov*rv
            indices=sorted(keep.nonzero().flatten().tolist(),key=lambda q:(-float(scores[q]),q))
            n_before=len(indices);predictions=[]
            def xyxy(t):
                cx,cy,w,h=t.detach().cpu().tolist()
                return [cx-w/2,cy-h/2,cx+w/2,cy+h/2]
            for q in indices[:a.top_k]:
                predictions.append(dict(query_id=q,subject_id=int(si[q]),object_id=int(oi[q]),predicate_id=int(ri[q]),
                    subject_score=float(sv[q]),object_score=float(ov[q]),relation_score=float(rv[q]),score=float(scores[q]),
                    subject_bbox=xyxy(result['sub_boxes'][0,q]),object_bbox=xyxy(result['obj_boxes'][0,q])))
            atomic_json(dst,dict(**im,width=width,height=height,predictions=predictions,n_before_cap=n_before,fingerprint=fingerprint))
            written+=1
            if written%100==0:print(split,'written',written,'resumed',skipped,flush=True)
        print(split,'complete',len(items),'written',written,'resumed',skipped,flush=True)
if __name__=='__main__':main()
