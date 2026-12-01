import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from grsf_eval.spice_setup import install_spice,NAMES,PREFIX

class SpiceSetupTests(unittest.TestCase):
    def test_install_local_zip_preserves_existing_jar(self):
        from pycocoevalcap.spice import spice
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'spice';(folder/'lib').mkdir(parents=True)
            existing=folder/'lib'/NAMES[0];existing.write_bytes(b'keep existing')
            jar=io.BytesIO()
            with zipfile.ZipFile(jar,'w') as z:z.writestr('META-INF/MANIFEST.MF','Manifest-Version: 1.0')
            archive=root/'stanford.zip'
            with zipfile.ZipFile(archive,'w') as z:
                for name in NAMES:z.writestr(PREFIX+name,jar.getvalue())
                z.writestr('../unwanted.txt','never extracted')
            with patch.object(spice,'__file__',str(folder/'spice.py')):install_spice(archive)
            self.assertEqual(existing.read_bytes(),b'keep existing')
            self.assertTrue(zipfile.is_zipfile(folder/'lib'/NAMES[1]))
            self.assertFalse((root/'unwanted.txt').exists())
if __name__=='__main__':unittest.main()
