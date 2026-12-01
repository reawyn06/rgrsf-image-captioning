import types
import unittest
import torch
from grsf_eval.decoding import decode_memory,caption_text
from grsf_eval.metrics import CaptionScorer,tokenize

class Toy:
    config=types.SimpleNamespace(max_positions=10)
    def decode(self,ids,memory,padding):
        out=torch.full((len(ids),ids.shape[1],5),-100.)
        for i,seq in enumerate(ids.tolist()):
            if len(seq)==1:out[i,-1]=torch.tensor([-100.,-100.,-3.,2.,1.9])
            elif seq[-1]==4:out[i,-1]=torch.tensor([-100.,-100.,4.,-2.,-2.])
            else:out[i,-1]=torch.tensor([-100.,-100.,.1,0.,0.])
        return out

class DecodingTests(unittest.TestCase):
    def decode(self,model=None,**kwargs):
        return decode_memory(model or Toy(),torch.zeros(1,2,1),torch.zeros(1,2,dtype=torch.bool),**kwargs)
    def test_beam_finds_better_sequence_than_greedy(self):
        self.assertEqual(self.decode(beams=1,alpha=0,max_tokens=2),[1,3,2])
        self.assertEqual(self.decode(beams=2,alpha=0,max_tokens=2),[1,4,2])
    def test_length_cap_and_bos_pad_forbidden(self):
        class NeverEnd(Toy):
            def decode(self,ids,memory,padding):
                return torch.tensor([9.,8.,-10.,5.,4.]).expand(len(ids),ids.shape[1],5)
        ids=self.decode(NeverEnd(),beams=2,alpha=.8,max_tokens=3)
        self.assertEqual(len(ids),4);self.assertNotIn(0,ids[1:]);self.assertNotIn(1,ids[1:])
    def test_eos_truncation_and_invalid_settings(self):
        self.assertEqual(caption_text([1,4,2,3],{'tokens':['p','b','e','x','dog']}),'dog')
        with self.assertRaises(ValueError):self.decode(beams=0)
        with self.assertRaises(ValueError):self.decode(alpha=float('nan'))
    def test_beam1_matches_model_greedy(self):
        from grsf.model import GRSF,ModelConfig
        from grsf.data import collate
        import sys
        from pathlib import Path

        from test_model import sample
        torch.manual_seed(3);torch.set_num_threads(1)
        m=GRSF(ModelConfig(hidden_dim=32,heads=4,bottleneck=8,decoder_layers=1,dropout=0.),12,torch.randn(151,512),torch.randn(51,512)).eval()
        b=collate([sample()]);memory,padding,_=m.encode(b)
        self.assertEqual(decode_memory(m,memory,padding,beams=1,max_tokens=5),m.generate(b,max_tokens=5)[0].tolist())

class MetricTests(unittest.TestCase):
    refs={1:['A cat sits on the mat.'],2:['Two dogs run in a field.'],3:['A person rides a bike.']}
    def test_ptb_punctuation_and_empty(self):
        out=tokenize({'1':['A cat, on a mat!','']})
        self.assertEqual(out['1'],['a cat on a mat',''])
    def test_perfect_better_than_wrong_and_ids_strict(self):
        scorer=CaptionScorer(self.refs)
        good=[dict(image_id=i,caption=v[0]) for i,v in self.refs.items()]
        bad=[dict(image_id=i,caption='unrelated words') for i in self.refs]
        g,_=scorer.score(good,'cider');b,_=scorer.score(bad,'cider')
        self.assertGreater(g['CIDEr'],b['CIDEr'])
        with self.assertRaises(ValueError):scorer.score(good[:-1],'cider')
        with self.assertRaises(ValueError):scorer.score(good+[good[0]],'cider')
    def test_core_outputs_finite(self):
        import math
        scorer=CaptionScorer(self.refs)
        scores,_=scorer.score([dict(image_id=i,caption=v[0]) for i,v in self.refs.items()],'core')
        self.assertEqual(len(scores),7);self.assertTrue(all(math.isfinite(x) for x in scores.values()))
if __name__=='__main__':unittest.main()
