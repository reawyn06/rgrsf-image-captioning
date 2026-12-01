import copy
import io
import unittest
import torch
from grsf.data import collate, validate_graph
from grsf.model import GRSF, ModelConfig, GraphLayer, geometry

torch.set_num_threads(1)

def sample(seed=1, empty=False, extra=False, outside=False):
    gen=torch.Generator().manual_seed(seed);m=0 if empty else 3
    index=torch.empty(2,0,dtype=torch.long) if empty else torch.tensor([[0,1],[1,2]])
    if extra and not empty:index=torch.tensor([[0,1,2],[1,2,0]])
    mask=torch.rand(m,196,generator=gen)
    if outside and m:mask[0]=0
    g=dict(image_id=seed,entity_label_id=torch.arange(1,m+1),
        entity_bbox_original=torch.tensor([[0.,0.,.3,.3],[.3,.2,.7,.9],[.7,.1,1.,.5]])[:m],
        entity_patch_overlap=mask,entity_region_valid=mask.sum(-1)>0,
        edge_index=index,predicate_label_id=torch.ones(index.shape[1],dtype=torch.long))
    return dict(visual=torch.randn(196,768,generator=gen),graph=g,caption=torch.tensor([1,4,5,2]),image_id=seed)

class ModelTests(unittest.TestCase):
    def model(self,gnn=True,bias=True):
        torch.manual_seed(49)
        c=ModelConfig(hidden_dim=32,bottleneck=8,heads=4,gnn_layers=2,decoder_layers=1,dropout=0.,gnn_enabled=gnn,grounding_bias_enabled=bias)
        return GRSF(c,12,torch.randn(151,512),torch.randn(51,512))
    def test_all_variants_backward_with_null_and_outside_crop(self):
        b=collate([sample(outside=True),sample(2,empty=True)])
        for gnn in (False,True):
            for bias in (False,True):
                m=self.model(gnn,bias);out=m(b,b['caption'][:,:-1]);out.square().mean().backward()
                self.assertTrue(torch.isfinite(out).all())
                for p in m.parameters():
                    if p.grad is not None:self.assertTrue(torch.isfinite(p.grad).all())
                self.assertIsNone(m.objects.weight.grad);self.assertIsNone(m.predicates.weight.grad)
                if gnn:self.assertGreater(m.gnn[0].incoming[0].weight.grad.abs().sum(),0)
                if bias:self.assertGreater(m.fusion.raw_lambda.grad.abs().sum(),0)
                _,_,aux=m.encode(b)
                self.assertEqual(aux['triplet_valid'].sum(1).tolist(),[2,1])
                self.assertEqual(aux['is_null'].sum().item(),1)
                self.assertEqual(aux['grounding'][1].sum().item(),0)
    def test_all_empty_batch(self):
        b=collate([sample(empty=True),sample(2,empty=True)]);m=self.model()
        out=m(b,b['caption'][:,:-1]);out.mean().backward()
        self.assertTrue(torch.isfinite(out).all());self.assertGreater(m.null.grad.abs().sum(),0)
    def test_packed_batch_matches_individual_with_padding(self):
        m=self.model().eval();a=sample();b=sample(2,extra=True)
        together=collate([a,b]);single=collate([a])
        x=m(together,together['caption'][:,:-1])[0];y=m(single,single['caption'][:,:-1])[0]
        torch.testing.assert_close(x,y,atol=2e-5,rtol=2e-5)
        b['visual']*=100;changed=collate([a,b])
        torch.testing.assert_close(x,m(changed,changed['caption'][:,:-1])[0],atol=2e-5,rtol=2e-5)
    def test_node_permutation_invariant(self):
        a=sample();b=copy.deepcopy(a);perm=torch.tensor([2,0,1]);inverse=torch.argsort(perm)
        for k in ('entity_label_id','entity_bbox_original','entity_patch_overlap','entity_region_valid'):b['graph'][k]=b['graph'][k][perm]
        b['graph']['edge_index']=inverse[b['graph']['edge_index']]
        m=self.model().eval();ba=collate([a]);bb=collate([b])
        torch.testing.assert_close(m(ba,ba['caption'][:,:-1]),m(bb,bb['caption'][:,:-1]),atol=2e-5,rtol=2e-5)
    def test_direction_changes_message(self):
        torch.manual_seed(3);layer=GraphLayer(8,0.);h=torch.randn(3,8);edge=torch.randn(1,8)
        self.assertFalse(torch.allclose(layer(h,edge,torch.tensor([[0],[1]])),layer(h,edge,torch.tensor([[1],[0]]))))
    def test_bias_off_ignores_grounding(self):
        m=self.model(bias=False).eval();v=torch.randn(2,196,32);s=torch.randn(2,3,32);valid=torch.ones(2,3,dtype=torch.bool)
        a=m.fusion(v,s,torch.zeros(2,3,196),valid);b=m.fusion(v,s,torch.rand(2,3,196),valid)
        for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=0,rtol=0)
    def test_causality_and_checkpoint_roundtrip(self):
        m=self.model().eval();b=collate([sample()]);ids=b['caption'].clone()
        before=m(b,ids);ids[:,2]=7;after=m(b,ids);torch.testing.assert_close(before[:,:2],after[:,:2])
        f=io.BytesIO();torch.save(m.state_dict(),f);f.seek(0)
        other=self.model().eval();other.load_state_dict(torch.load(f,weights_only=True));torch.testing.assert_close(m(b,ids),other(b,ids))
        self.assertTrue((m.generate(b,max_tokens=3)[:,1:] != 1).all())
    def test_geometry_and_invalid_data(self):
        boxes=torch.tensor([[0.,0.,1.,1.],[0.,0.,1.,1.]]);g=geometry(boxes,torch.tensor([[0],[1]]))
        self.assertEqual(g.shape,(1,12));self.assertEqual(g[0,8].item(),1.)
        self.assertEqual(g[0,10].item(),0.);self.assertEqual(g[0,11].item(),1.)
        s=sample();validate_graph(s['graph'],s['visual']);s['graph']['edge_index'][0,0]=3
        with self.assertRaises(ValueError):validate_graph(s['graph'],s['visual'])
if __name__=='__main__':unittest.main()
