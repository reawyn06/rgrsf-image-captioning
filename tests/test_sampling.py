import importlib.util
from pathlib import Path
import unittest
p=Path(__file__).resolve().parents[1]/'grsf/caption_sampling.py'
spec=importlib.util.spec_from_file_location('sampling',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Tests(unittest.TestCase):
    def test_repeat_and_order(self):
        a={i:m.caption_index(49,2,i,5) for i in range(100)}
        self.assertEqual(a,{i:m.caption_index(49,2,i,5) for i in reversed(range(100))})
    def test_range_and_diversity(self):
        values=[m.caption_index(49,e,139,5) for e in range(100)]
        self.assertEqual(set(values),set(range(5)))
    def test_seed_and_epoch(self):
        a=[m.caption_index(49,0,i,5) for i in range(100)]
        self.assertNotEqual(a,[m.caption_index(206,0,i,5) for i in range(100)])
        self.assertNotEqual(a,[m.caption_index(49,1,i,5) for i in range(100)])
    def test_single_and_empty(self):
        self.assertEqual(m.caption_index(49,0,1,1),0)
        with self.assertRaises(ValueError):m.caption_index(49,0,1,0)
