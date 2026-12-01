import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from grsf_extract.core import LABELS
from grsf.data import load_pt,collate,to_device
from grsf.visualization import boxed,clip_frame,heatmap,panel_grid,graph_picture
from grsf_eval.runtime import load_evaluation,write_json

def main():
    p=argparse.ArgumentParser(description='Audit original/cropped bbox, patch masks, graph, optional fusion attention')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--graph-dir',type=Path,required=True)
    p.add_argument('--image-id',type=int,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--max-triplets',type=int,default=6);p.add_argument('--device',default='cpu');a=p.parse_args()
    if a.out_dir.exists():raise FileExistsError(a.out_dir)
    gd=a.graph_dir if a.graph_dir.is_absolute() else a.root/a.graph_dir
    g=load_pt(gd/f'{a.image_id:012d}.pt');meta=g['metadata']
    with Image.open(a.root/'datasets/coco/images'/meta['folder']/meta['filename']) as im:image=im.convert('RGB')
    labels=[LABELS['CLASSES'][int(i)] for i in g['entity_label_id']];frame=clip_frame(image)
    panels=[('Original RGB bbox',boxed(image,g['entity_bbox_original'].tolist(),labels)),
            ('CLIP center crop bbox',boxed(frame,g['entity_bbox_clip'].tolist(),labels))]
    aux={}
    if a.checkpoint:
        model,ds,ck,_=load_evaluation(a.root,a.checkpoint,gd.name,gd,0,a.device)
        idx=next(i for i,r in enumerate(ds.rows) if r['image_id']==a.image_id)
        offset=sum(len(r['captions']) for r in ds.rows[:idx]);batch=to_device(collate([ds[offset]]),a.device)
        model.capture_attention(True)
        with torch.inference_mode():_,_,aux=model.encode(batch)
    relations=[]
    for j,(s,o) in enumerate(g['edge_index'].T.tolist()):
        text=f"{labels[s]} {LABELS['REL_CLASSES'][int(g['predicate_label_id'][j])]} {labels[o]}"
        relations.append(dict(edge=j,subject=s,object=o,text=text,confidence=float(g['triplet_confidence'][j])))
        if j>=a.max_triplets:continue
        mask=torch.maximum(g['entity_patch_overlap'][s],g['entity_patch_overlap'][o]);mask=mask/mask.max().clamp_min(1e-6)
        panels.append((f'Edge {j}: {text}\nGrounding prior',heatmap(frame,mask.tolist())))
        if 'token_indices' in aux:
            selected=(aux['token_indices'][0]==j).nonzero().flatten()
            if len(selected):
                t=int(selected[0])
                if aux.get('attention_sv') is not None:panels.append((f'Edge {j}: semantic -> visual\nDisplay normalized by map max',heatmap(frame,aux['attention_sv'][0,t].cpu().tolist(),True)))
                if aux.get('attention_vs') is not None:panels.append((f'Edge {j}: visual -> semantic\nDisplay normalized by map max',heatmap(frame,aux['attention_vs'][0,:,t].cpu().tolist(),True)))
    a.out_dir.mkdir(parents=True);panel_grid(panels,a.out_dir/'grounding_attention.png');graph_picture(g).save(a.out_dir/'scene_graph.png')
    write_json(a.out_dir/'relations.json',dict(image_id=a.image_id,relations=relations,diagnostics=g['diagnostics'],
        note='Attention is diagnostic; not evidence of causal or correct grounding. Edge numbers match graph drawing.'))
    if aux:torch.save({k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in aux.items()},a.out_dir/'attention.pt')
    print(a.out_dir)
if __name__=='__main__':main()
