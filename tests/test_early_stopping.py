import unittest
from grsf.early_stopping import EarlyStopping

class Tests(unittest.TestCase):
    def test_five_consecutive(self):
        e=EarlyStopping();self.assertFalse(e.update(.5))
        for _ in range(4):self.assertFalse(e.update(.5))
        self.assertTrue(e.update(.4))
    def test_reset(self):
        e=EarlyStopping();e.update(.5)
        for _ in range(4):e.update(.4)
        self.assertFalse(e.update(.6));self.assertEqual(e.bad_epochs,0)
    def test_resume_same_stop(self):
        e=EarlyStopping();e.update(.5);e.update(.4);e.update(.4)
        r=EarlyStopping();r.load_state_dict(e.state_dict())
        for v in [.4,.4,.4]:self.assertEqual(e.update(v),r.update(v))
        self.assertTrue(r.stopped)
        t=EarlyStopping();t.load_state_dict(r.state_dict());self.assertTrue(t.stopped)
    def test_delta_accumulates(self):
        e=EarlyStopping(min_delta=.1);e.update(1.)
        e.update(1.05);self.assertEqual(e.bad_epochs,1)
        e.update(1.11);self.assertEqual(e.bad_epochs,0)
    def test_disabled(self):
        e=EarlyStopping(patience=0)
        for _ in range(20):self.assertFalse(e.update(.5))
    def test_nonfinite_and_settings(self):
        for v in [float('nan'),float('inf'),float('-inf')]:
            with self.assertRaises(FloatingPointError):EarlyStopping().update(v)
        with self.assertRaises(ValueError):EarlyStopping(patience=-1)
        with self.assertRaises(ValueError):EarlyStopping().load_state_dict(EarlyStopping(patience=2).state_dict())

if __name__=='__main__':unittest.main()
