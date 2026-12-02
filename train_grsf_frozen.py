"""GRSF v2 trainer selecting the best checkpoint by validation CIDEr."""
import argparse
from gnn_pretrain import BLOCKS, freeze_graph, pretrain
import hashlib
import math
from grsf.early_stopping import EarlyStopping
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from checkpoint_provenance import resume_config_matches
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from grsf.data import CaptionDataset,collate,to_device,load_pt,resolve_graph,raw_config,resolve_region
from grsf.model import GRSF,ModelConfig
from grsf_eval.metrics import CaptionScorer,scorer_metadata
from grsf_eval.runtime import generate,references,write_json

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_checkpoint(path,payload):
    tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)

def check_manifests(train,val,label_hash):
    # Fingerprints differ by split; compare actual extraction/graph policies.
    keys=('schema_version','merge_iou','preprocess','grid','patch','empty_region','core_hash','builder_hash')
    for k in keys:
        if train['config'][k] != val['config'][k]:
            raise ValueError(f'Train/val graph policy differs: {k}')
    for manifest in (train,val):
        if manifest['labels_hash'] != label_hash:
            raise ValueError('Graph/CLIP label mapping hash differs')
    if {int(x['image_id']) for x in train['items']} & {int(x['image_id']) for x in val['items']}:
        raise ValueError('Train/val overlap')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--train-graph',type=Path)
    p.add_argument('--val-graph',type=Path)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--variant',choices=['A00','A10','A01','A11','B0','B1','B2','B3','B4','X11'],default='A11')
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,default=49)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--patience',type=int,default=10,help='Stop after this many epochs without val CIDEr improvement; 0 disables')
    p.add_argument('--min-delta',type=float,default=0.,help='Minimum CIDEr gain to reset patience')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--accumulation',type=int,default=2)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--caption-policy',choices=['one-per-image','all'],default='one-per-image')
    p.add_argument('--hidden-dim',type=int,default=768)
    p.add_argument('--heads',type=int,default=8)
    p.add_argument('--decoder-layers',type=int,default=3)
    p.add_argument('--max-images',type=int,default=0)
    p.add_argument('--val-max-images',type=int,default=0)
    p.add_argument('--max-words',type=int,default=30)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--label-smoothing',type=float,default=0.)
    p.add_argument('--resume',action='store_true',help='Resume last.pt at an epoch boundary')
    p.add_argument('--val-num-beams',type=int,default=1)
    p.add_argument('--val-length-penalty',type=float,default=0.)
    p.add_argument('--gnn-layers',type=int,default=2)
    p.add_argument('--dropout',type=float,default=.1)
    p.add_argument('--validation-mode',choices=['none','hard','soft','hard-soft'],default='none')
    p.add_argument('--validation-confidence',type=float,default=.1)
    p.add_argument('--validation-similarity',type=float,default=.2)
    p.add_argument('--validation-center',type=float,default=.2)
    p.add_argument('--validation-temperature',type=float,default=.1)
    p.add_argument('--train-region',type=Path)
    p.add_argument('--val-region',type=Path)
    p.add_argument('--scheduler',choices=['none','cosine'],default='none')
    p.add_argument('--schedule-epochs',type=int,default=40)
    p.add_argument('--pretrain-epochs', type=int, default=0)
    p.add_argument('--frozen-gnn', type=Path)
    a=p.parse_args()
    if a.pretrain_epochs < 0 or (a.pretrain_epochs and (a.frozen_gnn or a.resume)):
        p.error('Use pretrain or frozen CE as separate stages')
    if a.variant not in ('A10','A11','B1','B2','B3') or not (a.pretrain_epochs or a.frozen_gnn):
        p.error('Choose A10, A11, B1, B2 or B3 for frozen CE or pretraining')
    if a.patience < 0 or not math.isfinite(a.min_delta) or a.min_delta < 0:p.error('Invalid patience/min-delta')
    early=EarlyStopping(a.patience,a.min_delta)
    if (a.variant=='X11') != (a.validation_mode!='none'):p.error('Use X11 for the optional validation extension; core variants require none')
    if a.scheduler=='cosine' and a.epochs>a.schedule_epochs:p.error('epochs cannot exceed schedule-epochs for cosine')
    if a.gnn_layers<1 or not 0<=a.dropout<1 or a.schedule_epochs<1:p.error('Invalid model/scheduler settings')
    if min(a.epochs,a.batch_size,a.accumulation,a.max_words) < 1: p.error('Positive counts required')
    if a.max_words+1 > 64: p.error('max-words must be <=63')
    if min(a.max_images,a.val_max_images,a.workers) < 0: p.error('Limits/workers cannot be negative')
    if a.val_num_beams<1 or a.val_length_penalty<0: p.error('Invalid validation decoding')
    random.seed(a.seed);torch.manual_seed(a.seed)
    device=torch.device(a.device)
    if device.type=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        torch.cuda.manual_seed_all(a.seed)
    root=a.root.resolve()
    vp=root/'data/caption_vocab_v2.json';lp=root/'features/reltr_label_clip_vocab_v2.pt'
    vocab=json.loads(vp.read_text(encoding='utf-8'));labels=load_pt(lp)
    if vocab['source_sha256'] != file_hash(root/'datasets/coco/dataset_coco.json'):
        raise ValueError('Caption source changed since vocabulary creation')
    a.train_graph=resolve_graph(root,'train',a.train_graph)
    a.val_graph=resolve_graph(root,'val',a.val_graph)
    if a.validation_mode!='none':
        a.train_region=a.train_region or resolve_region(root,a.train_graph)
        a.val_region=a.val_region or resolve_region(root,a.val_graph)
    elif a.train_region or a.val_region:p.error('Region caches require X11')
    train=CaptionDataset(root,a.train_graph,'train',vocab,a.max_words,a.max_images,a.train_region)
    val=CaptionDataset(root,a.val_graph,'val',vocab,a.max_words,a.val_max_images,a.val_region)
    if a.validation_mode!='none':
        for key in ('encoder','extractor_hash'):
            if train.region_manifest['config'][key]!=val.region_manifest['config'][key]:raise ValueError('Train/val region encoder differs')
    if not len(train) or not len(val): raise ValueError('Empty dataset')
    check_manifests(train.manifest,val.manifest,labels['metadata']['labels_hash'])
    raw_train=raw_config(root,train.manifest);raw_val=raw_config(root,val.manifest)
    policy_keys=('checkpoint_hash','split_hash','threshold','top_k','labels_hash','exporter_hash','preprocess','score','rank','reltr_model_hash')
    for key in policy_keys:
        if raw_train[key] != raw_val[key]: raise ValueError(f'RelTR train/val policy differs: {key}')
    if raw_train['split_hash'] != vocab['source_sha256']: raise ValueError('RelTR/caption split source differs')
    if a.caption_policy=='one-per-image':train.use_one_caption_per_image(a.seed)
    loader_options=dict(pin_memory=device.type=='cuda')
    if a.workers:loader_options.update(persistent_workers=True,prefetch_factor=2)
    loader=DataLoader(train,**loader_options,batch_size=a.batch_size,shuffle=True,num_workers=a.workers,collate_fn=collate)
    validation=DataLoader(val,**loader_options,batch_size=a.batch_size,num_workers=a.workers,collate_fn=collate)
    scorer=CaptionScorer(references(root,val.rows));scorer_env=scorer_metadata()
    modes={'B0':'visual_only','B1':'graph_only','B2':'concat','B3':'one_directional'}
    ablation=a.variant if a.variant.startswith('A') else ('A11' if a.variant=='X11' else 'A10')
    c=ModelConfig(hidden_dim=a.hidden_dim,heads=a.heads,decoder_layers=a.decoder_layers,
        gnn_layers=a.gnn_layers,dropout=a.dropout,fusion_mode=modes.get(a.variant,'bidirectional'),
        gnn_enabled=ablation[1]=='1' and a.variant!='B0',grounding_bias_enabled=ablation[2]=='1',
        validation_mode=a.validation_mode,validation_confidence=a.validation_confidence,
        validation_similarity=a.validation_similarity,validation_center=a.validation_center,
        validation_temperature=a.validation_temperature)
    model=GRSF(c,len(vocab['tokens']),labels['object_embeddings'],labels['predicate_embeddings']).to(device)
    graph_source = dict(seed=a.seed, model=asdict(c), labels=file_hash(lp),
                        train=file_hash(a.train_graph/'manifest.json'),
                        val=file_hash(a.val_graph/'manifest.json'),
                        train_images=a.max_images, val_images=a.val_max_images)
    if a.pretrain_epochs:
        pretrain(model, loader, validation, a, device, graph_source, to_device, save_checkpoint)
        return
    graph_checkpoint = load_pt(a.frozen_gnn)
    saved_source = graph_checkpoint['provenance']
    # Fusion and spatial bias are downstream of the four pretrained blocks.
    expected = dict(graph_source, model=dict(graph_source['model'],
        fusion_mode=saved_source['model']['fusion_mode'],
        grounding_bias_enabled=saved_source['model']['grounding_bias_enabled']))
    if saved_source != expected:
        raise ValueError('GNN checkpoint seed, model or dataset differs')
    for name in BLOCKS:
        getattr(model, name).load_state_dict(graph_checkpoint['blocks'][name])
    freeze_graph(model)
    del graph_checkpoint
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=a.lr,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.schedule_epochs) if a.scheduler=='cosine' else None
    provenance=dict(raw=raw_train,graph=train.manifest['config'],labels_metadata=labels['metadata'],
        labels_map_hash=train.manifest['labels_hash'],region_encoder=train.region_manifest['config'] if a.validation_mode!='none' else None)
    config=dict(frozen_gnn_sha256=file_hash(a.frozen_gnn),suite_version='2.1',provenance=provenance,args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ('resume','epochs')},
        model=asdict(c),vocab_hash=file_hash(vp),label_hash=file_hash(lp),
        train_manifest_hash=file_hash(a.train_graph/'manifest.json'),val_manifest_hash=file_hash(a.val_graph/'manifest.json'),
        checkpoint_metric='val_CIDEr',scorer=scorer_env,decoding_length='includes EOS, excludes BOS',precision='float32',scheduler=a.scheduler,
        torch_version=str(torch.__version__),
        source_hashes={str(f.relative_to(Path(__file__).parent)):file_hash(f) for f in
            [Path(__file__),Path(__file__).with_name('gnn_pretrain.py'),*sorted((Path(__file__).parent/'grsf').glob('*.py')),*sorted((Path(__file__).parent/'grsf_eval').glob('*.py'))]})
    run=a.run_dir;start=0;best=float('inf');best_cider=float('-inf')
    if a.resume:
        ck=load_pt(run/'last.pt')
        if not resume_config_matches(ck['config'], config): raise ValueError('Resume configuration/source differs; pre-early-stopping checkpoints require original source')
        if 'early_stopping' not in ck: raise ValueError('Checkpoint lacks early stopping state; use original source or start a new run')
        early.load_state_dict(ck['early_stopping'])
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        start=ck['epoch']+1;best=ck['best_val_ce'];best_cider=ck['best_val_cider']
        if scheduler is not None:scheduler.load_state_dict(ck['scheduler'])
        torch.set_rng_state(ck['rng'])
        if device.type=='cuda': torch.cuda.set_rng_state_all(ck['cuda_rng'])
    else:
        if run.exists() and any(run.iterdir()): raise FileExistsError(f'Run directory not empty: {run}')
        run.mkdir(parents=True,exist_ok=True)
        (run/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        (run/'vocab.json').write_text(json.dumps(vocab,ensure_ascii=False),encoding='utf-8')
    write_json(run/'validation_references.json',scorer.refs)
    print('device=',device,'parameters=',sum(p.numel() for p in model.parameters() if p.requires_grad),
          'train_images=',len(train.rows),'val_images=',len(val.rows),'train_samples=',len(train),'caption_policy=',a.caption_policy,flush=True)
    if early.stopped:
        print('Early stopping already reached in last.pt; no additional epochs. Best: best_val_cider.pt')
        return
    for epoch in range(start,a.epochs):
        train.set_epoch(epoch)
        t0=time.time();model.train();freeze_graph(model);opt.zero_grad(set_to_none=True)
        total=0.;num_tokens=0;group_tokens=0
        data_wait=0.;wait_start=time.perf_counter()
        for step,b in enumerate(loader):
            data_wait+=time.perf_counter()-wait_start
            nt=int(b['caption'][:,1:].ne(0).sum())
            b=to_device(b,device);target=b['caption'][:,1:]
            logits=model(b,b['caption'][:,:-1])
            loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),ignore_index=0,
                reduction='sum',label_smoothing=a.label_smoothing)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward();group_tokens+=nt
            total+=loss.item();num_tokens+=nt
            if (step+1)%a.accumulation==0 or step+1==len(loader):
                # Token-normalized gradient, including the final partial accumulation group.
                for param in model.parameters():
                    if param.grad is not None: param.grad.div_(group_tokens)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step();opt.zero_grad(set_to_none=True);group_tokens=0
            if (step+1)%20==0 or step+1==len(loader):
                print(f'epoch={epoch+1} batch={step+1}/{len(loader)} train_ce={total/num_tokens:.4f}',flush=True)
            wait_start=time.perf_counter()
        if device.type=='cuda':torch.cuda.synchronize(device)
        train_seconds=time.time()-t0
        validation_start=time.time()
        model.eval();vsum=0.;vcount=0
        with torch.no_grad():
            for b in validation:
                b=to_device(b,device);target=b['caption'][:,1:];logits=model(b,b['caption'][:,:-1])
                loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),ignore_index=0,reduction='sum')
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite validation loss')
                vsum+=loss.item();vcount+=int(target.ne(0).sum())
        value=vsum/vcount;improved=value<best;best=min(best,value)
        if device.type=='cuda':torch.cuda.synchronize(device)
        val_ce_seconds=time.time()-validation_start
        generation_start=time.time()
        preds=generate(model,val,vocab,device,a.val_num_beams,a.val_length_penalty,a.max_words+1,a.batch_size,a.workers)
        if device.type=='cuda':torch.cuda.synchronize(device)
        generation_seconds=time.time()-generation_start
        metric_start=time.time()
        predpath=run/'validation'/f'epoch_{epoch+1:03d}.json'
        write_json(predpath,preds)
        metric_values,per_image=scorer.score(preds,'cider')
        cider=metric_values['CIDEr'];stop_now=early.update(cider);cider_improved=cider>best_cider;best_cider=max(best_cider,cider)
        write_json(predpath.with_name(predpath.stem+'_metrics.json'),dict(metrics=metric_values,per_image=per_image))
        record=dict(train_seconds=train_seconds,data_wait_seconds=data_wait,val_ce_seconds=val_ce_seconds,generation_seconds=generation_seconds,metric_io_seconds=time.time()-metric_start,early_stopping=early.state_dict(),stopped_early=stop_now,lr=opt.param_groups[0]['lr'],val_CIDEr=cider,epoch=epoch+1,train_ce=total/num_tokens,val_ce=value,seconds=time.time()-t0,
            lambda_values=torch.nn.functional.softplus(model.fusion.raw_lambda).detach().cpu().tolist() if c.grounding_bias_enabled and hasattr(model,'fusion') else [0.,0.],
            gates=model.fusion.gates.sigmoid().detach().cpu().tolist() if hasattr(model,'fusion') else [],
            cuda_peak_mb=torch.cuda.max_memory_allocated(device)/1024**2 if device.type=='cuda' else None)
        print(record,flush=True)
        with (run/'history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record)+'\n')
        if scheduler is not None:scheduler.step()
        ck=dict(early_stopping=early.state_dict(),training_budget_epochs=a.epochs,scheduler=scheduler.state_dict() if scheduler else None,model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,best_val_ce=best,best_val_cider=best_cider,
            config=config,vocab=vocab,rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        save_checkpoint(run/'last.pt',ck)
        if improved:save_checkpoint(run/'best_val_ce.pt',ck)
        if cider_improved:save_checkpoint(run/'best_val_cider.pt',ck)
        print(f'Early stopping: {early.bad_epochs}/{a.patience} non-improving epochs (0 patience = disabled)',flush=True)
        if stop_now:
            print(f'Early stopping at epoch {epoch+1}; best validation CIDEr={best_cider:.6f}',flush=True)
            break
    print('Training complete. Selected checkpoint: best_val_cider.pt. Full metrics require evaluate_grsf.py.')
if __name__=='__main__':main()
