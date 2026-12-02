from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import checkpoint_provenance


class ResumeProvenanceTests(unittest.TestCase):
    def test_identical_configuration_is_accepted(self):
        config = {"source_hashes": {"model.py": "abc"}, "args": {"seed": 49}}
        self.assertTrue(checkpoint_provenance.resume_config_matches(config, dict(config)))

    def test_missing_mapping_rejects_changed_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            fake_module = str(Path(folder) / "checkpoint_provenance.py")
            with patch.object(checkpoint_provenance, "__file__", fake_module):
                self.assertFalse(checkpoint_provenance.resume_config_matches(
                    {"source_hashes": {"model.py": "old"}},
                    {"source_hashes": {"model.py": "new"}}))

    def test_only_explicit_hash_pairs_are_migrated(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "checkpoint_source_renames.json"
            manifest.write_text(json.dumps({
                "grsf_v2/model.py": {"path": "grsf/model.py", "before": "old-model", "after": "new-model"},
                "grsf_eval_v2/metrics.py": {"path": "grsf_eval/metrics.py", "before": "old-metric", "after": "new-metric"},
            }), encoding="ascii")
            saved = dict(source_hashes={"grsf_v2/model.py": "old-model"},
                         args={"seed": 49}, scorer={"hashes": {"metrics.py": "old-metric"}})
            current = dict(source_hashes={"grsf/model.py": "new-model"},
                           args={"seed": 49}, scorer={"hashes": {"metrics.py": "new-metric"}})
            with patch.object(checkpoint_provenance, "__file__", str(Path(folder) / "checkpoint_provenance.py")):
                self.assertTrue(checkpoint_provenance.resume_config_matches(saved, current))
                self.assertFalse(checkpoint_provenance.resume_config_matches(saved, dict(current, args={"seed": 206})))
                self.assertFalse(checkpoint_provenance.resume_config_matches(saved, dict(current, source_hashes={"grsf/model.py": "unknown"})))
                self.assertFalse(checkpoint_provenance.resume_config_matches(saved, dict(current, scorer={"hashes": {}})))
