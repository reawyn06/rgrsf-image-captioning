import hashlib
import json
from pathlib import Path
import unittest

from checkpoint_provenance import resume_config_matches


class ResumeProvenanceTests(unittest.TestCase):
    def test_only_recorded_source_migration_is_accepted(self):
        root = Path(__file__).resolve().parents[1]
        table = json.loads((root / 'checkpoint_source_renames.json').read_text())
        old_name = 'grsf_v2/model.py'
        entry = table[old_name]
        digest = hashlib.sha256((root / entry['path']).read_bytes()).hexdigest()

        metrics = table['grsf_eval_v2/metrics.py']
        old_scorer = {'hashes': {'metrics.py': metrics['before'], 'cider.py': 'external'}}
        new_scorer = {'hashes': {'metrics.py': metrics['after'], 'cider.py': 'external'}}
        saved = dict(source_hashes={old_name.replace('/', chr(92)): entry['before']},
                     provenance={'seed': 49}, scorer=old_scorer)
        current = dict(source_hashes={entry['path']: digest}, provenance={'seed': 49}, scorer=new_scorer)

        self.assertTrue(resume_config_matches(saved, current))
        self.assertFalse(resume_config_matches(saved, dict(current, scorer={'hashes': {}})))
        self.assertFalse(resume_config_matches(saved, dict(current, provenance={'seed': 206})))
        self.assertFalse(resume_config_matches(saved, dict(current, source_hashes={entry['path']: 'changed'})))
        self.assertFalse(resume_config_matches(saved, dict(current, source_hashes={
            entry['path']: digest, 'unmapped.py': digest})))
