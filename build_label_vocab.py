"""Fresh CLIP Text dictionary with explicit VG background rows and metadata."""
import argparse
from pathlib import Path
from grsf_extract.core import LABELS,digest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--model',default='openai/clip-vit-base-patch16',help='HF model ID or local directory')
    p.add_argument('--revision',default=None,help='Prefer pinned HF commit for reproducibility')
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    import torch
    from transformers import CLIPModel,CLIPTokenizer
    kwargs={'revision':a.revision} if a.revision else {}
    model=CLIPModel.from_pretrained(a.model,**kwargs).to(a.device).eval()
    tokenizer=CLIPTokenizer.from_pretrained(a.model,**kwargs)
    def encode(labels):
        # Background rows deliberately zero. Real label IDs remain 1-based.
        batches=[]
        with torch.inference_mode():
            for i in range(1,len(labels),32):
                inputs=tokenizer(labels[i:i+32],padding=True,truncation=True,return_tensors='pt').to(a.device)
                pooled=model.text_model(**inputs).pooler_output
                x=model.text_projection(pooled)
                batches.append(torch.nn.functional.normalize(x,dim=-1).cpu())
        x=torch.cat(batches)
        return torch.cat([torch.zeros(1,x.shape[1]),x])
    result=dict(object_embeddings=encode(LABELS['CLASSES']),predicate_embeddings=encode(LABELS['REL_CLASSES']),
                object_labels=LABELS['CLASSES'],predicate_labels=LABELS['REL_CLASSES'],
                metadata=dict(schema_version='grsf_label_v2',model=a.model,revision=a.revision,
                              resolved_commit=getattr(model.config,'_commit_hash',None),labels_hash=digest(LABELS),
                              template='raw_label',normalization='L2',background='zero',projection_dim=model.config.projection_dim))
    out=a.root.resolve()/'features/reltr_label_clip_vocab_v2.pt';out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError(f'{out} exists; archive it explicitly before rerunning')
    tmp=out.with_suffix('.tmp');torch.save(result,tmp);tmp.replace(out)
    print(out,result['object_embeddings'].shape,result['predicate_embeddings'].shape)
if __name__=='__main__':main()
