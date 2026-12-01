"""Build graph caches from raw RelTR JSON. visual_clip remains untouched."""
import argparse
import json
from pathlib import Path
from grsf_extract.core import atomic_json,build_graph,digest,file_hash

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--raw-dir',type=Path,required=True)
    p.add_argument('--merge-iou',type=float,required=True,help='Select on validation, then freeze')
    p.add_argument('--clip-preprocess',required=True,choices=['hf_shortest224_center224'],help='Explicit confirmation of legacy feature geometry')
    p.add_argument('--format',choices=['pt','json'],default='pt')
    a=p.parse_args()
    if not 0<a.merge_iou<=1:p.error('merge-iou must be in (0,1]')
    raw=a.raw_dir.resolve();manifest=json.loads((raw/'manifest.json').read_text())
    raw_fingerprint=digest(manifest)
    cfg=dict(schema_version='grsf_v2',raw_fingerprint=raw_fingerprint,merge_iou=a.merge_iou,
             preprocess=a.clip_preprocess,grid=14,patch=16,empty_region='zero_no_fallback',
             core_hash=file_hash(Path(__file__).parent/'grsf_extract/core.py'),builder_hash=file_hash(__file__))
    fingerprint=digest(cfg);out=a.root.resolve()/'features/graph_v2'/fingerprint[:16]/manifest['split']
    out.mkdir(parents=True,exist_ok=True)
    graph_manifest=dict(config=cfg,items=manifest['items'],labels_hash=manifest['config']['labels_hash'])
    mp=out/'manifest.json'
    if mp.exists() and json.loads(mp.read_text())!=graph_manifest:raise RuntimeError('Manifest mismatch')
    atomic_json(mp,graph_manifest)
    if a.format=='pt':import torch
    summary=dict(images=0,entities=0,edges=0,empty_graphs=0,invalid_regions=0)
    for im in manifest['items']:
        path=raw/f"{im['image_id']:012d}.json";r=json.loads(path.read_text())
        if r['fingerprint']!=raw_fingerprint or r['image_id']!=im['image_id']:raise ValueError(f'Wrong record {path}')
        graph=build_graph(r['predictions'],r['width'],r['height'],a.merge_iou)
        ent=graph['entities'];edges=graph['edges'];m=len(ent);n=len(edges)
        payload=dict(schema_version='grsf_v2',image_id=im['image_id'],image_width=r['width'],image_height=r['height'],
            entity_label_id=[e['label'] for e in ent],entity_bbox_original=[e['bbox'] for e in ent],
            entity_bbox_clip=graph['entity_bbox_clip'],entity_patch_overlap=graph['entity_patch_overlap'],
            entity_region_valid=graph['entity_region_valid'],entity_confidence=[e['confidence'] for e in ent],
            merge_count=[e['count'] for e in ent],edge_index=[[e['subject'] for e in edges],[e['object'] for e in edges]],
            predicate_label_id=[e['predicate'] for e in edges],triplet_confidence=[e['score'] for e in edges],
            occurrence_bbox_s=[e['subject_bbox'] for e in edges],occurrence_bbox_o=[e['object_bbox'] for e in edges],
            metadata=dict(**cfg,fingerprint=fingerprint,folder=im['folder'],filename=im['filename'],orientation='legacy_no_transpose',
                          raw_record_hash=file_hash(path)),diagnostics=graph['diagnostics'])
        dst=out/f"{im['image_id']:012d}.{a.format}"
        if a.format=='pt':
            for key in ('entity_label_id','merge_count','edge_index','predicate_label_id'):
                payload[key]=torch.tensor(payload[key],dtype=torch.long)
            for key in ('entity_bbox_original','entity_bbox_clip','entity_patch_overlap','entity_confidence','triplet_confidence','occurrence_bbox_s','occurrence_bbox_o'):
                payload[key]=torch.tensor(payload[key],dtype=torch.float32)
            payload['entity_region_valid']=torch.tensor(payload['entity_region_valid'],dtype=torch.bool)
            for key in ('entity_bbox_original','entity_bbox_clip'):payload[key]=payload[key].reshape(m,4)
            payload['entity_patch_overlap']=payload['entity_patch_overlap'].reshape(m,196)
            for key in ('occurrence_bbox_s','occurrence_bbox_o'):payload[key]=payload[key].reshape(n,4)
            payload['edge_index']=payload['edge_index'].reshape(2,n)
            tmp=dst.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(dst)
        else:atomic_json(dst,payload)
        summary['images']+=1;summary['entities']+=m;summary['edges']+=n
        summary['empty_graphs']+=int(n==0);summary['invalid_regions']+=graph['diagnostics']['invalid_regions']
    atomic_json(out/'summary.json',summary);print(out);print(summary)
if __name__=='__main__':main()
