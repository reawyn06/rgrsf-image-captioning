"""Caption a new image without COCO IDs or precomputed COCO feature files."""
import time
from pathlib import Path
import torch
from PIL import Image
from grsf_extract.core import file_hash,digest,LABELS
from grsf.model import GRSF,ModelConfig
from grsf.data import load_pt,collate,to_device,validate_graph
from grsf.extractors import RelTRExtractor,ClipExtractor,graph_payload
from grsf_eval.decoding import decode_memory,caption_text

class CaptionEngine:
    def __init__(self,checkpoint,reltr_repo,reltr_checkpoint,device='cpu',clip_model=None):
        started=time.perf_counter();self.device=device;self.ck=load_pt(checkpoint)
        self.config=ModelConfig(**self.ck['config']['model']);state=self.ck['model']
        if 'provenance' not in self.ck['config']:
            raise ValueError('Export/inference requires a checkpoint trained with train_grsf.py (embedded extraction provenance)')
        self.provenance=self.ck['config']['provenance']
        if self.provenance['labels_map_hash']!=digest(LABELS):raise ValueError('RelTR label dictionary differs')
        lm=self.provenance['labels_metadata'];revision=lm.get('resolved_commit') or lm.get('revision')
        self.clip=ClipExtractor(clip_model or lm.get('model','openai/clip-vit-base-patch16'),revision,device)
        self.reltr=None
        if self.config.fusion_mode!='visual_only':
            if file_hash(reltr_checkpoint)!=self.provenance['raw']['checkpoint_hash']:raise ValueError('RelTR checkpoint differs from training')
            if file_hash(Path(reltr_repo)/'models/reltr.py')!=self.provenance['raw']['reltr_model_hash']:raise ValueError('RelTR source differs from training')
            self.reltr=RelTRExtractor(reltr_repo,reltr_checkpoint,device)
        if self.config.validation_mode!='none':
            expected=self.provenance['region_encoder']['encoder']
            for key in ('resolved_commit','region_template','region_crop'):
                if expected.get(key)!=self.clip.metadata.get(key):raise ValueError('Online region encoder mismatch: '+key)
        self.model=GRSF(self.config,len(self.ck['vocab']['tokens']),state['objects.weight'],state['predicates.weight']).to(device).eval()
        self.model.load_state_dict(state,strict=True);self.load_seconds=time.perf_counter()-started

    @torch.inference_mode()
    def caption(self,image,beams=2,alpha=.8,max_tokens=31):
        t0=time.perf_counter();image=image.convert('RGB') # legacy orientation convention, shared by CLIP and RelTR
        visual=self.clip.visual(image).float()
        raw=self.provenance['raw'];cfg=self.provenance['graph']
        predictions=self.reltr(image,raw['threshold'],raw['top_k']) if self.reltr is not None else []
        graph=graph_payload(predictions,*image.size,cfg['merge_iou'])
        if self.config.validation_mode!='none':graph['region_similarity']=self.clip.similarities(image,graph)
        validate_graph(graph,visual)
        b=to_device(collate([dict(visual=visual,graph=graph,caption=torch.tensor([1,2]),image_id=0)]),self.device)
        self.model.capture_attention(True)
        memory,padding,aux=self.model.encode(b)
        ids=decode_memory(self.model,memory,padding,beams,alpha,max_tokens)
        if str(self.device).startswith('cuda'):torch.cuda.synchronize()
        result=dict(caption=caption_text(ids,self.ck['vocab']),seconds=time.perf_counter()-t0,
            load_seconds=self.load_seconds,entities=len(graph['entity_label_id']),relations=len(graph['predicate_label_id']),
            invalid_regions=int((~graph['entity_region_valid']).sum()),decoding=dict(beams=beams,alpha=alpha,max_tokens=max_tokens),
            orientation='RGB_no_exif_transpose',clip_revision=self.clip.metadata.get('resolved_commit'))
        return result,graph,aux,visual

def open_image(path,max_bytes=20*1024*1024,max_pixels=25000000):
    path=Path(path)
    if path.stat().st_size>max_bytes:raise ValueError('Image exceeds size limit')
    with Image.open(path) as im:
        if im.format not in ('JPEG','PNG'):raise ValueError('Only JPEG/PNG supported')
        if im.width*im.height>max_pixels:raise ValueError('Image exceeds pixel limit')
        return im.convert('RGB')
