from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import patch
import torch
from PIL import Image
from test_model import sample
from grsf.model import ModelConfig,GRSF
from grsf.data import collate
from grsf.extractors import graph_payload,region_inputs
from grsf.visualization import clip_frame,heatmap,panel_grid
from grsf.inference import open_image
from grsf_extract.core import LABELS,digest

torch.set_num_threads(1)
def make(mode='bidirectional',validation='none'):
    torch.manual_seed(7)
    c=ModelConfig(hidden_dim=32,heads=4,bottleneck=8,decoder_layers=1,dropout=0.,fusion_mode=mode,
        grounding_bias_enabled=mode=='bidirectional',gnn_enabled=mode!='visual_only',validation_mode=validation)
    return GRSF(c,12,torch.randn(151,512),torch.randn(51,512))

class CompleteTests(unittest.TestCase):
    def test_all_fusion_modes_backward_and_memory(self):
        b=collate([sample(),sample(2,empty=True)])
        for mode,length in [('visual_only',196),('graph_only',2),('concat',198),('one_directional',198),('bidirectional',198)]:
            m=make(mode);memory,_,_=m.encode(b);self.assertEqual(memory.shape[1],length)
            out=m(b,b['caption'][:,:-1]);out.square().mean().backward()
            self.assertTrue(torch.isfinite(out).all())
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
    def test_visual_only_independent_of_graph(self):
        m=make('visual_only').eval();b=collate([sample()])
        torch.testing.assert_close(m.encode(b)[0],m.encode({'visual':b['visual']})[0]);self.assertFalse(hasattr(m,'gnn'))
    def test_one_directional_semantic_not_cross_updated(self):
        m=make('one_directional').eval();b=collate([sample()]);tokens=[]
        hook=m.triplet.register_forward_hook(lambda module,args,out:tokens.append(out.detach()))
        memory,_,_=m.encode(b);hook.remove();torch.testing.assert_close(memory[:,196:][0],tokens[0])
    def test_hard_filter_all_relations_null_after_gnn(self):
        b=collate([sample()]);b['region_similarity']=torch.full((2,),-.5);b['triplet_confidence']=torch.ones(2)
        m=make(validation='hard');called=[];hook=m.gnn[0].register_forward_hook(lambda *args:called.append(True))
        memory,_,aux=m.encode(b);hook.remove()
        self.assertTrue(called);self.assertEqual(aux['is_null'].sum(),1);self.assertEqual(aux['triplet_valid'].sum(),1)
        self.assertEqual(aux['grounding'].sum(),0);self.assertTrue(torch.isfinite(memory).all())
    def test_soft_prior_only_visual_to_semantic(self):
        m=make(validation='soft').eval();m.capture_attention();b=collate([sample()])
        b['region_similarity']=torch.tensor([.8,.1]);b['triplet_confidence']=torch.ones(2)
        _,_,first=m.encode(b);sv=first['attention_sv'].clone();vs=first['attention_vs'].clone()
        b['region_similarity']=torch.tensor([.1,.8]);_,_,second=m.encode(b)
        torch.testing.assert_close(sv,second['attention_sv']);self.assertFalse(torch.allclose(vs,second['attention_vs']))
    def test_validation_scores_required(self):
        with self.assertRaises(ValueError):make(validation='soft').encode(collate([sample()]))
    def test_online_empty_graph_and_region_crop(self):
        g=graph_payload([],500,300,.5);self.assertEqual(g['edge_index'].shape,(2,0))
        self.assertEqual(region_inputs(Image.new('RGB',(500,300)),g),([],[]))
        b=collate([dict(visual=torch.randn(196,768),graph=g,caption=torch.tensor([1,2]),image_id=0)])
        self.assertTrue(torch.isfinite(make()(b,b['caption'][:,:-1])).all())
    def test_visual_audit_and_image_limits(self):
        image=Image.new('RGB',(501,300),'blue');frame=clip_frame(image);self.assertEqual(frame.size,(224,224))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'image.png';image.save(path);self.assertEqual(open_image(path).size,image.size)
            with self.assertRaises(ValueError):open_image(path,max_bytes=1)
            with self.assertRaises(ValueError):open_image(path,max_pixels=1)
            panel_grid([('image',image),('mask',heatmap(frame,[0.]*196))],root/'audit.png');self.assertTrue((root/'audit.png').is_file())
    def test_online_engine_with_mocked_frozen_encoders(self):
        from grsf.inference import CaptionEngine
        from dataclasses import asdict
        model=make();provenance=dict(raw={'checkpoint_hash':'hash','reltr_model_hash':'hash','threshold':.25,'top_k':30},graph={'merge_iou':.5},
            labels_map_hash=digest(LABELS),labels_metadata={'model':'mock'})
        ck=dict(model=model.state_dict(),vocab={'tokens':['<pad>','<bos>','<eos>','<unk>']+[str(i) for i in range(8)]},config={'model':asdict(model.config),'provenance':provenance})
        class MockClip:
            metadata={'resolved_commit':None}
            def __init__(self,*args):pass
            def visual(self,image):return torch.ones(196,768)
        class MockRel:
            def __init__(self,*args):pass
            def __call__(self,*args):return []
        with patch('grsf.inference.load_pt',return_value=ck),patch('grsf.inference.file_hash',return_value='hash'),patch('grsf.inference.ClipExtractor',MockClip),patch('grsf.inference.RelTRExtractor',MockRel):
            engine=CaptionEngine('checkpoint','repo','reltr',device='cpu');result,_,_,_=engine.caption(Image.new('RGB',(400,300)),beams=1,max_tokens=3)
            self.assertIsInstance(result['caption'],str);self.assertEqual(result['relations'],0);self.assertGreater(result['seconds'],0)
if __name__=='__main__':unittest.main()
