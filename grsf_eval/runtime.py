import hashlib
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader,Dataset
from grsf.data import CaptionDataset,collate,to_device,load_pt,resolve_graph,raw_config,resolve_region
from grsf.model import GRSF,ModelConfig
from .decoding import decode_memory,caption_text

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

class ImageDataset(Dataset):
    def __init__(self,captions):
        self.captions=captions;self.offsets=[];offset=0
        for row in captions.rows:self.offsets.append(offset);offset+=len(row['captions'])
    def __len__(self):return len(self.offsets)
    def __getitem__(self,i):return self.captions[self.offsets[i]]

def references(root,rows):
    wanted={r['image_id'] for r in rows}
    result={}
    for im in json.loads((Path(root)/'datasets/coco/dataset_coco.json').read_text(encoding='utf-8'))['images']:
        i=int(im['cocoid'])
        if i in wanted:result[i]=[s.get('raw',' '.join(s['tokens'])) for s in im['sentences']]
    if set(result)!=wanted:raise ValueError('Reference IDs missing')
    return result

@torch.no_grad()
def generate(model,dataset,vocab,device,beams=2,alpha=.8,max_tokens=31,batch_size=4,workers=0):
    if min(batch_size,beams,max_tokens)<1 or workers<0:raise ValueError('Invalid generation counts')
    was_training=model.training;model.eval();result=[]
    loader=DataLoader(ImageDataset(dataset),batch_size=batch_size,shuffle=False,num_workers=workers,
                      collate_fn=collate,generator=torch.Generator().manual_seed(0))
    try:
        for batch in loader:
            b=to_device(batch,device);memory,padding,_=model.encode(b)
            if beams == 1:
                # Match decode_memory greedy's log-softmax choice and special-token policy.
                ids=torch.ones(len(b['image_id']),1,dtype=torch.long,device=device)
                done=torch.zeros(len(ids),dtype=torch.bool,device=device)
                for _ in range(max_tokens):
                    logp=model.decode(ids,memory,padding)[:,-1].float().log_softmax(-1)
                    logp[:,0:2]=float('-inf')
                    if not torch.isfinite(logp[:,2:]).all():raise FloatingPointError('Nonfinite decoding probabilities')
                    nxt=logp.argmax(-1).masked_fill(done,0)
                    ids=torch.cat([ids,nxt[:,None]],1);done=done|nxt.eq(2)
                    if done.all():break
                for iid,sequence in zip(b['image_id'].tolist(),ids.tolist()):
                    result.append(dict(image_id=iid,caption=caption_text(sequence,vocab)))
            else:
                for j,i in enumerate(b['image_id'].tolist()):
                    ids=decode_memory(model,memory[j:j+1],padding[j:j+1],beams,alpha,max_tokens)
                    result.append(dict(image_id=i,caption=caption_text(ids,vocab)))
            if len(result)%100==0 or len(result)==len(dataset.rows):print(f'generated {len(result)}/{len(dataset.rows)}',flush=True)
    finally:model.train(was_training)
    return result

def load_evaluation(root,checkpoint,split,graph_dir,max_images,device):
    root=Path(root).resolve();ck=load_pt(checkpoint);state=ck['model'];vocab=ck['vocab']
    if sha(root/'datasets/coco/dataset_coco.json')!=vocab['source_sha256']:raise ValueError('Caption source differs')
    gd=resolve_graph(root,split,graph_dir)
    region=resolve_region(root,gd) if ck['config']['model'].get('validation_mode','none')!='none' else None
    ds=CaptionDataset(root,gd,split,vocab,ck['config']['args']['max_words'],max_images,region)
    if region is not None:
        expected=ck['config']['provenance']['region_encoder']
        for key in ('encoder','extractor_hash'):
            if expected[key]!=ds.region_manifest['config'][key]:raise ValueError('Evaluation region encoder differs')
    config=ck['config'];train_gd=Path(config['args']['train_graph'])
    # Resolve moved projects by the recorded fingerprint directory and split.
    if not train_gd.exists():train_gd=root/'features/graph_v2'/train_gd.parent.name/'train'
    if sha(train_gd/'manifest.json')!=config['train_manifest_hash']:raise ValueError('Training graph manifest differs')
    train_manifest=json.loads((train_gd/'manifest.json').read_text())
    for key in ('merge_iou','preprocess','grid','patch','empty_region','core_hash','builder_hash'):
        if train_manifest['config'][key]!=ds.manifest['config'][key]:raise ValueError('Graph policy differs: '+key)
    if train_manifest['labels_hash']!=ds.manifest['labels_hash']:raise ValueError('Graph label map differs')
    train_raw=raw_config(root,train_manifest);eval_raw=raw_config(root,ds.manifest)
    for key in ('checkpoint_hash','split_hash','threshold','top_k','labels_hash','exporter_hash','preprocess','score','rank','reltr_model_hash'):
        if train_raw[key]!=eval_raw[key]:raise ValueError('RelTR policy differs: '+key)
    c=ModelConfig(**config['model'])
    model=GRSF(c,len(vocab['tokens']),state['objects.weight'],state['predicates.weight']).to(device)
    model.load_state_dict(state);model.eval()
    return model,ds,ck,gd
