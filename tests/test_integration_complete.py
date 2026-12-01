import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import torch
from grsf.data import build_vocab,CaptionDataset,collate,resolve_graph
from test_model import sample

def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=True).encode()).hexdigest()

class CompletePipelineTests(unittest.TestCase):
    def test_complete_train_resume_baselines_extension_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'datasets/coco').mkdir(parents=True);(root/'data').mkdir(exist_ok=True)
            images=[dict(cocoid=i,split=s,sentences=[dict(tokens=['trainword' if s=='train' else 'valonly','object'])])
                    for i,s in [(1,'train'),(2,'train'),(3,'val'),(4,'val'),(5,'val')]]
            source=root/'datasets/coco/dataset_coco.json';source.write_text(json.dumps({'images':images}))
            vocab=build_vocab(source,min_count=1)
            self.assertIn('trainword',vocab['tokens']);self.assertNotIn('valonly',vocab['tokens'])
            (root/'data/caption_vocab_v2.json').write_text(json.dumps(vocab))
            rawcfg=dict(checkpoint_hash='ck',split_hash=hashlib.sha256(source.read_bytes()).hexdigest(),threshold=.25,top_k=30,
                labels_hash='labels',exporter_hash='ex',preprocess='RGB',score='product',rank='desc',reltr_model_hash='reltr')
            paths={}
            for split,ids in [('train',[1,2]),('val',[3,4,5])]:
                items=[dict(image_id=i,folder='val2014',filename=f'{i}.jpg') for i in ids]
                raw=dict(config=rawcfg,split=split,items=items)
                rp=root/'data/reltr_v2/full'/split;rp.mkdir(parents=True);(rp/'manifest.json').write_text(json.dumps(raw))
                cfg=dict(schema_version='grsf_v2',raw_fingerprint=digest(raw),merge_iou=.5,preprocess='hf_shortest224_center224',grid=14,patch=16,
                         empty_region='zero_no_fallback',core_hash='core',builder_hash='builder')
                gd=root/'features/graph_v2'/digest(cfg)[:16]/split;gd.mkdir(parents=True);paths[split]=gd
                (gd/'manifest.json').write_text(json.dumps(dict(config=cfg,items=items,labels_hash='labels')))
                (gd/'summary.json').write_text(json.dumps(dict(images=len(ids))))
                vd=root/'features/visual_clip/val2014';vd.mkdir(parents=True,exist_ok=True)
                for i in ids:
                    s=sample(i,empty=i==2);g=s['graph'];g.update(schema_version='grsf_v2',metadata=dict(fingerprint=digest(cfg),folder='val2014'))
                    g['triplet_confidence']=torch.full((g['edge_index'].shape[1],),.9)
                    torch.save(g,gd/f'{i:012d}.pt')
                    torch.save(s['visual'],vd/(f'{i:012d}.pt' if i==2 else f'{i}.pt'))
            torch.save(dict(object_embeddings=torch.randn(151,512),predicate_embeddings=torch.randn(51,512),metadata=dict(labels_hash='labels')),
                       root/'features/reltr_label_clip_vocab_v2.pt')
            self.assertEqual(resolve_graph(root,'train'),paths['train'])
            ds=CaptionDataset(root,paths['train'],'train',vocab);batch=collate([ds[0],ds[1]])
            self.assertEqual(batch['node_ptr'].tolist(),[0,3,3])
            env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            def run(args):
                r=subprocess.run([sys.executable,*args],env=env,text=True,capture_output=True)
                self.assertEqual(r.returncode,0,r.stdout+'\n'+r.stderr)
            base=['train_grsf.py','--root',str(root),'--run-dir',str(root/'run'),'--device','cpu',
                '--hidden-dim','32','--heads','4','--decoder-layers','1','--batch-size','2','--max-images','0','--val-max-images','0']
            run(base+['--epochs','1']);run(base+['--epochs','2','--resume'])
            ck=torch.load(root/'run/last.pt',weights_only=True);self.assertEqual(ck['epoch'],1)
            self.assertEqual(ck['config']['checkpoint_metric'],'val_CIDEr')
            run(['evaluate_grsf.py','--root',str(root),'--checkpoint',str(root/'run/best_val_cider.pt'),
                 '--out-dir',str(root/'eval'),'--metrics','core','--max-tokens','4','--device','cpu'])
            metrics=json.loads((root/'eval/metrics.json').read_text())['metrics']
            self.assertEqual(set(metrics),{'BLEU-1','BLEU-2','BLEU-3','BLEU-4','METEOR','ROUGE_L','CIDEr'})
            run(['score_predictions.py','--evaluation-dir',str(root/'eval'),'--metrics','cider'])
            run(['tune_beam_grsf.py','--root',str(root),'--checkpoint',str(root/'run/best_val_cider.pt'),
                 '--out-dir',str(root/'tune'),'--max-images','0','--beams','1','2','--length-penalties','0',
                 '--max-tokens','4','--device','cpu'])
            self.assertEqual(json.loads((root/'tune/selected_decoding.json').read_text())['protocol']['split'],'val')

            run(['export_model.py','--checkpoint',str(root/'run/best_val_cider.pt'),'--out-dir',str(root/'deploy')])
            self.assertTrue((root/'deploy/model.pt').is_file())
            self.assertNotIn('optimizer',torch.load(root/'deploy/model.pt',weights_only=True))
            for variant in ['B0','B1','B2','B3']:
                command=base.copy();command[command.index('--run-dir')+1]=str(root/variant)
                run(command+['--variant',variant,'--epochs','1'])
                run(['evaluate_grsf.py','--root',str(root),'--checkpoint',str(root/variant/'best_val_cider.pt'),
                     '--out-dir',str(root/(variant+'_eval')),'--metrics','cider','--max-tokens','3','--device','cpu'])
            for split,gd in paths.items():
                manifest=json.loads((gd/'manifest.json').read_text())
                cfg=dict(schema='region_similarity_v2',graph_fingerprint=digest(manifest['config']),encoder={'test':'fixed'},extractor_hash='test')
                rd=root/'features/region_validation_v2'/digest(cfg)[:16]/split;rd.mkdir(parents=True)
                (rd/'manifest.json').write_text(json.dumps(dict(config=cfg,items=manifest['items'])))
                (rd/'summary.json').write_text(json.dumps(dict(images=len(manifest['items']))))
                for item in manifest['items']:
                    iid=item['image_id'];gp=gd/f'{iid:012d}.pt';g=torch.load(gp,weights_only=True)
                    torch.save(dict(image_id=iid,similarities=torch.full_like(g['triplet_confidence'],.4),
                        graph_sha256=hashlib.sha256(gp.read_bytes()).hexdigest(),fingerprint=digest(cfg)),rd/f'{iid:012d}.pt')
            command=base.copy();command[command.index('--run-dir')+1]=str(root/'X11')
            run(command+['--variant','X11','--validation-mode','hard-soft','--epochs','1'])
            run(['evaluate_grsf.py','--root',str(root),'--checkpoint',str(root/'X11/best_val_cider.pt'),
                 '--out-dir',str(root/'X11_eval'),'--metrics','cider','--max-tokens','3','--device','cpu'])

if __name__=='__main__':unittest.main()
