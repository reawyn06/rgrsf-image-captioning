import json
from pathlib import Path
import tempfile
import unittest
from summarize_experiments import summarize,POLICY

class ReportingTests(unittest.TestCase):
    def test_sample_sd_paired_effects_and_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=[]
            for v,base in [('A00',0),('A10',1),('A01',2),('A11',4)]:
                for seed in [49,206,1404]:
                    p=Path(tmp)/f'{v}_{seed}.json';protocol={k:None for k in POLICY};protocol.update(variant=v,seed=seed)
                    p.write_text(json.dumps(dict(protocol=protocol,metrics={'CIDEr':base+seed/10000})));paths.append(p)
            result=summarize(paths)
            self.assertEqual(len(result['summary']),4)
            self.assertEqual(len(result['per_seed']),12)
            self.assertEqual(result['per_seed'][0], {'variant':'A00','seed':49,'CIDEr':.0049})
            interaction=[x for x in result['paired_effects'] if x['comparison']=='(A11-A10)-(A01-A00)'][0]
            self.assertAlmostEqual(interaction['mean'],1.);self.assertEqual(interaction['n'],3)
            self.assertGreater(result['summary'][0]['sample_sd'],0)
            with self.assertRaises(ValueError):summarize(paths+[paths[0]])
            rec=json.loads(paths[0].read_text());rec['protocol']['decoding']={'beams':4};paths[0].write_text(json.dumps(rec))
            with self.assertRaises(ValueError):summarize(paths)
if __name__=='__main__':unittest.main()
