"""Online extraction mirrors frozen offline RelTR/CLIP conventions."""
import sys
import math
from pathlib import Path
import torch
from grsf_extract.core import build_graph,LABELS,digest,file_hash

def prediction_records(result,threshold,top_k):
    probs=[result[k].softmax(-1)[0,:,:-1] for k in ('sub_logits','obj_logits','rel_logits')]
    if [x.shape[-1] for x in probs]!=[151,151,51]:raise ValueError('Unexpected RelTR classes')
    (sv,si),(ov,oi),(rv,ri)=[x.max(-1) for x in probs]
    keep=(sv>threshold)&(ov>threshold)&(rv>threshold)&(si>0)&(oi>0)&(ri>0)
    scores=sv*ov*rv
    indices=sorted(keep.nonzero().flatten().tolist(),key=lambda q:(-float(scores[q]),q))[:top_k]
    def box(t):
        cx,cy,w,h=t.detach().cpu().tolist();return [cx-w/2,cy-h/2,cx+w/2,cy+h/2]
    return [dict(query_id=q,subject_id=int(si[q]),object_id=int(oi[q]),predicate_id=int(ri[q]),
        subject_score=float(sv[q]),object_score=float(ov[q]),relation_score=float(rv[q]),score=float(scores[q]),
        subject_bbox=box(result['sub_boxes'][0,q]),object_bbox=box(result['obj_boxes'][0,q])) for q in indices]

class RelTRExtractor:
    def __init__(self,repo,checkpoint,device='cpu'):
        import torchvision.transforms as T
        repo=Path(repo).resolve();sys.path.insert(0,str(repo))
        from models.backbone import Backbone,Joiner
        from models.position_encoding import PositionEmbeddingSine
        from models.transformer import Transformer
        from models.reltr import RelTR
        backbone=Joiner(Backbone('resnet50',False,False,False),PositionEmbeddingSine(128,normalize=True));backbone.num_channels=2048
        tr=Transformer(d_model=256,dropout=.1,nhead=8,dim_feedforward=2048,num_encoder_layers=6,
                       num_decoder_layers=6,normalize_before=False,return_intermediate_dec=True)
        self.model=RelTR(backbone,tr,num_classes=151,num_rel_classes=51,num_entities=100,num_triplets=200)
        # Only load a trusted RelTR checkpoint supplied by the researcher.
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        self.model.load_state_dict(state['model'],strict=True)
        self.model.to(device).eval().requires_grad_(False);self.device=device
        self.transform=T.Compose([T.Resize(800),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
    @torch.inference_mode()
    def __call__(self,image,threshold=.25,top_k=30):
        return prediction_records(self.model(self.transform(image.convert('RGB')).unsqueeze(0).to(self.device)),threshold,top_k)

def graph_payload(predictions,width,height,merge_iou,image_id=0):
    graph=build_graph(predictions,width,height,merge_iou);ent=graph['entities'];edges=graph['edges'];m=len(ent);n=len(edges)
    g=dict(schema_version='grsf_v2',image_id=image_id,image_width=width,image_height=height,
        entity_label_id=torch.tensor([e['label'] for e in ent],dtype=torch.long),
        entity_bbox_original=torch.tensor([e['bbox'] for e in ent],dtype=torch.float32).reshape(m,4),
        entity_bbox_clip=torch.tensor(graph['entity_bbox_clip'],dtype=torch.float32).reshape(m,4),
        entity_patch_overlap=torch.tensor(graph['entity_patch_overlap'],dtype=torch.float32).reshape(m,196),
        entity_region_valid=torch.tensor(graph['entity_region_valid'],dtype=torch.bool),
        edge_index=torch.tensor([[e['subject'] for e in edges],[e['object'] for e in edges]],dtype=torch.long).reshape(2,n),
        predicate_label_id=torch.tensor([e['predicate'] for e in edges],dtype=torch.long),
        triplet_confidence=torch.tensor([e['score'] for e in edges],dtype=torch.float32),diagnostics=graph['diagnostics'])
    return g

def region_inputs(image,graph):
    """Axis-aligned enclosing union crops on original RGB; text preserves ordered roles."""
    w,h=image.size;crops=[];texts=[]
    for j,(s,o) in enumerate(graph['edge_index'].T.tolist()):
        a=graph['entity_bbox_original'][s].tolist();b=graph['entity_bbox_original'][o].tolist()
        box=(max(0,math.floor(min(a[0],b[0])*w)),max(0,math.floor(min(a[1],b[1])*h)),
             min(w,math.ceil(max(a[2],b[2])*w)),min(h,math.ceil(max(a[3],b[3])*h)))
        crops.append(image.crop(box))
        sl=LABELS['CLASSES'][int(graph['entity_label_id'][s])];ol=LABELS['CLASSES'][int(graph['entity_label_id'][o])]
        rel=LABELS['REL_CLASSES'][int(graph['predicate_label_id'][j])]
        texts.append(f'{sl} {rel} {ol}')
    return crops,texts

class ClipExtractor:
    def __init__(self,model='openai/clip-vit-base-patch16',revision=None,device='cpu'):
        from transformers import CLIPModel,CLIPImageProcessor,CLIPTokenizer
        kwargs={'revision':revision} if revision else {}
        self.model=CLIPModel.from_pretrained(model,**kwargs).to(device).eval().requires_grad_(False)
        self.processor=CLIPImageProcessor.from_pretrained(model,**kwargs)
        self.tokenizer=CLIPTokenizer.from_pretrained(model,**kwargs);self.device=device
        p=self.processor
        if p.size.get('shortest_edge')!=224 or p.crop_size!={'height':224,'width':224} or not p.do_center_crop or not p.do_resize:
            raise ValueError('Expected HF shortest224 center224 processor')
        if self.model.config.vision_config.patch_size!=16 or self.model.config.vision_config.hidden_size!=768 or self.model.config.projection_dim!=512:
            raise ValueError('Expected CLIP ViT-B/16 hidden768 projection512')
        self.metadata=dict(model=model,revision=revision,resolved_commit=getattr(self.model.config,'_commit_hash',None),
                           processor=p.to_dict(),region_template='subject predicate object',region_crop='original_enclosing_bbox_floor_ceil_v1')
    @torch.inference_mode()
    def visual(self,image):
        pixels=self.processor(images=image,return_tensors='pt')['pixel_values'].to(self.device)
        return self.model.vision_model(pixel_values=pixels).last_hidden_state[0,1:].cpu().contiguous()
    @torch.inference_mode()
    def similarities(self,image,graph,batch_size=16):
        crops,texts=region_inputs(image,graph);out=[]
        for start in range(0,len(crops),batch_size):
            pv=self.processor(images=crops[start:start+batch_size],return_tensors='pt')['pixel_values'].to(self.device)
            tx=self.tokenizer(texts[start:start+batch_size],padding=True,truncation=True,return_tensors='pt').to(self.device)
            vi=self.model.visual_projection(self.model.vision_model(pixel_values=pv).pooler_output)
            te=self.model.text_projection(self.model.text_model(**tx).pooler_output)
            score=(torch.nn.functional.normalize(vi,dim=-1)*torch.nn.functional.normalize(te,dim=-1)).sum(-1)
            out.append(score.cpu())
        return torch.cat(out) if out else torch.empty(0)
