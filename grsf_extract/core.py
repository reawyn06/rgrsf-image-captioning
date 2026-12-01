"""Deterministic graph construction, no ML dependencies."""
import hashlib
import json
import math
from pathlib import Path

LABELS = json.loads(Path(__file__).with_name('labels.json').read_text())

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def checked_box(box):
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        raise ValueError('Nonfinite or malformed bbox')
    b = [min(1., max(0., float(x))) for x in box]
    if b[2] <= b[0] or b[3] <= b[1]:
        raise ValueError('Degenerate bbox after clipping')
    return b

def iou(a, b):
    inter = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    aa = (a[2]-a[0])*(a[3]-a[1]); bb = (b[2]-b[0])*(b[3]-b[1])
    return inter / (aa + bb - inter) if aa+bb-inter else 0.

def crop_masks(boxes, width, height, size=224, patch=16):
    """HF shortest-edge integer resize + center crop. Row-major grid; no fallback."""
    if width <= 0 or height <= 0 or size % patch:
        raise ValueError('Invalid image or patch dimensions')
    if width <= height:
        rw, rh = size, int(size * height / width)
    else:
        rw, rh = int(size * width / height), size
    ox, oy = (rw-size)//2, (rh-size)//2
    masks, transformed, valid = [], [], []
    for b in boxes:
        x1,y1,x2,y2 = b[0]*rw-ox,b[1]*rh-oy,b[2]*rw-ox,b[3]*rh-oy
        clipped = [min(size,max(0.,x)) / size for x in (x1,y1,x2,y2)]
        row=[]
        for j in range(size//patch):
            for i in range(size//patch):
                dx=max(0.,min(x2,(i+1)*patch)-max(x1,i*patch))
                dy=max(0.,min(y2,(j+1)*patch)-max(y1,j*patch))
                row.append(dx*dy/(patch*patch))
        masks.append(row);transformed.append(clipped);valid.append(sum(row)>0)
    return masks, transformed, valid

def build_graph(predictions, width, height, merge_iou):
    if not 0 < merge_iou <= 1:
        raise ValueError('merge_iou must be in (0,1]')
    entities=[]; mapped={}; occurrences=[]
    for pos,p in enumerate(predictions):
        if not 1 <= p['subject_id'] < len(LABELS['CLASSES']) or not 1 <= p['object_id'] < len(LABELS['CLASSES']):
            raise ValueError('Background or invalid object label')
        if not 1 <= p['predicate_id'] < len(LABELS['REL_CLASSES']):
            raise ValueError('Background or invalid predicate')
        for role in ('subject','object'):
            occurrences.append((pos,role,p[role+'_id'],checked_box(p[role+'_bbox']),p[role+'_score'],p['query_id']))
    occurrences.sort(key=lambda v:(-v[4],v[5],v[1],v[0]))
    for pos,role,label,box,score,query in occurrences:
        candidates=[(iou(box,e['bbox']),i) for i,e in enumerate(entities) if e['label']==label]
        best=max(candidates,key=lambda x:(x[0],-x[1])) if candidates else None
        if best and best[0]>=merge_iou:
            idx=best[1];e=entities[idx];n=e['count']
            e['bbox']=[(n*a+b)/(n+1) for a,b in zip(e['bbox'],box)]
            e['count']+=1;e['confidence']=max(e['confidence'],score)
        else:
            idx=len(entities);entities.append(dict(label=label,bbox=box,count=1,confidence=score))
        mapped[pos,role]=idx
    edges={};self_loops=0;duplicates=0
    for pos,p in enumerate(predictions):
        s,o=mapped[pos,'subject'],mapped[pos,'object']
        if s==o:
            self_loops+=1;continue
        key=(s,p['predicate_id'],o)
        if key in edges:
            duplicates+=1
            if p['score']<=edges[key]['score']:continue
        edges[key]=dict(subject=s,object=o,predicate=p['predicate_id'],score=p['score'],
                        subject_bbox=checked_box(p['subject_bbox']),object_bbox=checked_box(p['object_bbox']))
    boxes=[e['bbox'] for e in entities]
    masks,clip_boxes,valid=crop_masks(boxes,width,height)
    return dict(entities=entities,edges=list(edges.values()),entity_bbox_clip=clip_boxes,
                entity_patch_overlap=masks,entity_region_valid=valid,
                diagnostics=dict(self_loops_removed=self_loops,duplicate_edges_removed=duplicates,
                                 invalid_regions=sum(not v for v in valid)))

def items_from_karpathy(path, split, limit=0):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    allowed={'train':{'train','restval'},'val':{'val'},'test':{'test'}}[split]
    items=[]; seen=set()
    for im in data['images']:
        if im['split'] not in allowed:continue
        name=im['filename'];image_id=int(im.get('cocoid',Path(name).stem.split('_')[-1]))
        if image_id in seen:raise ValueError(f'Duplicate image id {image_id}')
        seen.add(image_id)
        folder=im.get('filepath') or ('train2014' if 'train2014' in name else 'val2014')
        if folder not in ('train2014','val2014') or Path(name).name != name:
            raise ValueError('Unexpected physical image path')
        items.append(dict(image_id=image_id,folder=folder,filename=name))
    items.sort(key=lambda x:x['image_id'])
    return items[:limit] if limit else items
