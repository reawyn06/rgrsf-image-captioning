import unittest
from grsf_extract.core import build_graph,crop_masks

def pred(q,sbox,obox,s=91,o=19,p=38,score=.9):
    return dict(query_id=q,subject_id=s,object_id=o,predicate_id=p,score=score,
                subject_score=score,object_score=score,subject_bbox=sbox,object_bbox=obox)

class Tests(unittest.TestCase):
    def test_outside_crop_no_fake_region(self):
        masks,boxes,valid=crop_masks([[0,0,.1,.1]],1000,224)
        self.assertFalse(valid[0]);self.assertEqual(sum(masks[0]),0)
    def test_square_full_box(self):
        masks,_,valid=crop_masks([[0,0,1,1]],224,224)
        self.assertTrue(valid[0]);self.assertEqual(masks[0],[1.]*196)
    def test_empty(self):
        g=build_graph([],640,480,.5)
        self.assertEqual(g['entities'],[]);self.assertEqual(g['edges'],[])
    def test_merge_and_dedup(self):
        p=pred(1,[.1,.1,.3,.4],[.5,.5,.8,.8])
        q=dict(p,query_id=2,score=.8,subject_score=.8,object_score=.8)
        g=build_graph([q,p],224,224,.5)
        self.assertEqual(len(g['entities']),2);self.assertEqual(len(g['edges']),1)
        self.assertEqual(g['diagnostics']['duplicate_edges_removed'],1)
        self.assertEqual(g,build_graph([p,q],224,224,.5))
    def test_multiple_relations_preserved(self):
        p=pred(1,[.1,.1,.3,.4],[.5,.5,.8,.8])
        g=build_graph([p,dict(p,query_id=2,predicate_id=20)],224,224,.5)
        self.assertEqual(len(g['edges']),2)
    def test_distinct_entities_same_labels(self):
        g=build_graph([pred(1,[0,0,.1,.1],[.8,.8,1,1],s=91,o=91)],224,224,.5)
        self.assertEqual(len(g['entities']),2);self.assertEqual(len(g['edges']),1)
    def test_bad_bbox_fails(self):
        with self.assertRaises(ValueError):build_graph([pred(1,[0,0,0,0],[0,0,1,1])],224,224,.5)
if __name__=='__main__':unittest.main()
