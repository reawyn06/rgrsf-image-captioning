"""Install exactly the two Stanford 3.6.0 resources, from HTTPS or a local ZIP."""
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

URL='https://nlp.stanford.edu/software/stanford-corenlp-full-2015-12-09.zip'
PREFIX='stanford-corenlp-full-2015-12-09/'
NAMES=('stanford-corenlp-3.6.0.jar','stanford-corenlp-3.6.0-models.jar')

def install_spice(archive=None):
    from pycocoevalcap.spice import spice
    lib=Path(spice.__file__).parent/'lib';lib.mkdir(exist_ok=True)
    missing=[name for name in NAMES if not (lib/name).is_file()]
    if not missing:print('SPICE resources already present.');return
    with tempfile.TemporaryDirectory(prefix='grsf_stanford_') as tmp:
        if archive is None:
            archive=Path(tmp)/'stanford.zip'
            print('Downloading official Stanford CoreNLP 3.6.0 resources over HTTPS...',flush=True)
            try:
                with urllib.request.urlopen(URL,timeout=60) as source,archive.open('wb') as dest:
                    shutil.copyfileobj(source,dest,1024*1024)
            except Exception as e:
                raise RuntimeError('Stanford download failed. Use --spice-zip with the original Stanford ZIP, '
                                   'or reuse the two 3.6.0 jars from your old environment.') from e
        with zipfile.ZipFile(archive) as z:
            for name in missing:
                # Fixed whitelist, no extractall and no archive paths used as destinations.
                with z.open(PREFIX+name) as source,(Path(tmp)/name).open('wb') as dest:
                    shutil.copyfileobj(source,dest)
                if not zipfile.is_zipfile(Path(tmp)/name):raise ValueError('Invalid JAR: '+name)
            for name in missing:shutil.copy2(Path(tmp)/name,lib/name)
    print('SPICE resources installed:',lib)
