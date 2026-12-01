"""Official pycocoevalcap scorers with portable Java subprocess wrappers."""
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading

PROFILES={'cider':('CIDEr',),'core':('BLEU','METEOR','ROUGE_L','CIDEr'),
          'full':('BLEU','METEOR','ROUGE_L','CIDEr','SPICE')}

def java_executable():return os.environ.get('GRSF_JAVA','java')

def java_version():
    r=subprocess.run([java_executable(),'-version'],capture_output=True,text=True,timeout=20)
    if r.returncode:raise RuntimeError(r.stderr)
    return (r.stderr or r.stdout).strip()

def tokenize(captions):
    from pycocoevalcap.tokenizer import ptbtokenizer as ptb
    jar=Path(ptb.__file__).parent/ptb.STANFORD_CORENLP_3_4_1_JAR
    ids=[k for k,v in captions.items() for _ in v]
    lines=[c.replace('\r',' ').replace('\n',' ') for values in captions.values() for c in values]
    if not ids:raise ValueError('No captions')
    # Files closed before Java opens them: also works with Windows file locking.
    with tempfile.TemporaryDirectory(prefix='grsf_ptb_') as tmp:
        src=Path(tmp)/'captions.txt';src.write_text('\n'.join(lines)+'\n',encoding='utf-8')
        r=subprocess.run([java_executable(),'-cp',str(jar),'edu.stanford.nlp.process.PTBTokenizer',
            '-preserveLines','-lowerCase',str(src)],capture_output=True,text=True,encoding='utf-8',timeout=300)
    if r.returncode:raise RuntimeError('PTBTokenizer failed: '+r.stderr[-4000:])
    output=r.stdout.split('\n')
    if output and output[-1]=='':output.pop()
    if len(output)!=len(ids):raise ValueError(f'PTB line mismatch: {len(output)} vs {len(ids)}')
    result={k:[] for k in captions}
    for iid,line in zip(ids,output):result[iid].append(' '.join(w for w in line.split() if w not in ptb.PUNCTUATIONS))
    return result

def meteor_score(gts,res):
    from pycocoevalcap.meteor import meteor
    folder=Path(meteor.__file__).parent
    with tempfile.TemporaryFile(mode='w+t',encoding='utf-8') as err:
        p=subprocess.Popen([java_executable(),'-Xmx2G','-jar',str(folder/meteor.METEOR_JAR),'-','-',
            '-stdio','-l','en','-norm'],cwd=folder,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=err,text=True,encoding='utf-8')
        # Timer prevents a blocked Java pipe from hanging the run indefinitely.
        timer=threading.Timer(1800,lambda:p.kill() if p.poll() is None else None);timer.daemon=True;timer.start()
        def line():
            value=p.stdout.readline().strip()
            if not value:
                err.seek(0);raise RuntimeError('METEOR terminated/timeout: '+err.read()[-4000:])
            return value
        try:
            stats=[]
            for iid in gts:
                strings=[x.replace('|||','').replace('\n',' ') for x in [*gts[iid],res[iid][0]]]
                p.stdin.write('SCORE ||| '+' ||| '.join(strings)+'\n');p.stdin.flush();stats.append(line())
            p.stdin.write('EVAL ||| '+' ||| '.join(stats)+'\n');p.stdin.flush()
            per=[float(line()) for _ in gts];total=float(line())
            return total,per
        finally:
            timer.cancel()
            if p.poll() is None:p.kill()
            p.wait();p.stdin.close();p.stdout.close()

def spice_score(gts,res):
    from pycocoevalcap.spice import spice
    folder=Path(spice.__file__).parent
    required=[folder/'lib/stanford-corenlp-3.6.0.jar',folder/'lib/stanford-corenlp-3.6.0-models.jar']
    missing=[str(p) for p in required if not p.exists()]
    if missing:raise FileNotFoundError('SPICE models missing. Run python check_eval.py --download-spice. '+str(missing))
    version=java_version();match=re.search(r'version "(\d+)',version)
    major=int(match.group(1)) if match else 8
    flags=[]
    if major>=9:
        for package in ('java.lang','java.lang.reflect','java.util','java.util.concurrent','java.io','java.math','java.net','java.text'):
            flags+=['--add-opens',f'java.base/{package}=ALL-UNNAMED']
    with tempfile.TemporaryDirectory(prefix='grsf_spice_') as tmp:
        src=Path(tmp)/'input.json';dst=Path(tmp)/'output.json'
        src.write_text(json.dumps([dict(image_id=i,test=res[i][0],refs=gts[i]) for i in gts]),encoding='utf-8')
        r=subprocess.run([java_executable(),'-Xmx4G',*flags,'-jar',str(folder/spice.SPICE_JAR),str(src),
            '-out',str(dst),'-subset','-silent'],cwd=folder,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=3600)
        if r.returncode:raise RuntimeError('SPICE failed: '+r.stderr[-6000:])
        rows=json.loads(dst.read_text(encoding='utf-8'))
    values={str(r['image_id']):float(r['scores']['All']['f']) for r in rows}
    if set(values)!=set(gts):raise ValueError('SPICE ID mismatch')
    per=[values[i] for i in gts]
    return sum(per)/len(per),per

def scorer_metadata():
    from pycocoevalcap.tokenizer import ptbtokenizer
    from pycocoevalcap.cider import cider,cider_scorer
    paths=[Path(__file__),Path(ptbtokenizer.__file__).parent/ptbtokenizer.STANFORD_CORENLP_3_4_1_JAR,
           Path(cider.__file__),Path(cider_scorer.__file__)]
    return dict(pycocoevalcap=importlib.metadata.version('pycocoevalcap'),java=java_version(),
                tokenizer='Stanford PTB lowercase + COCO punctuation removal',cider_scale='native; not multiplied by 100',
                hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

class CaptionScorer:
    def __init__(self,references):
        if len(references)<2 or any(not v for v in references.values()):raise ValueError('Need references for at least two images; CIDEr IDF is degenerate for one image')
        self.refs={str(i):v for i,v in sorted(references.items(),key=lambda pair:int(pair[0]))}
        self.tokenized=tokenize(self.refs)
    def score(self,predictions,profile='full'):
        if profile not in PROFILES:raise ValueError('Unknown metric profile')
        if len({int(p['image_id']) for p in predictions})!=len(predictions):raise ValueError('Duplicate prediction ID')
        pred={str(p['image_id']):[p['caption']] for p in predictions}
        if set(pred)!=set(self.refs):raise ValueError('Prediction/reference IDs must match exactly')
        res=tokenize({i:pred[i] for i in self.refs});gts=self.tokenized
        metrics={};per={i:{} for i in self.refs}
        for name in PROFILES[profile]:
            if name=='BLEU':
                from pycocoevalcap.bleu.bleu import Bleu
                scores,rows=Bleu(4).compute_score(gts,res,verbose=0)
                for j,value in enumerate(scores):
                    key=f'BLEU-{j+1}';metrics[key]=float(value)
                    for i,v in zip(gts,rows[j]):per[i][key]=float(v)
                continue
            if name=='CIDEr':
                from pycocoevalcap.cider.cider import Cider
                value,rows=Cider().compute_score(gts,res)
            elif name=='ROUGE_L':
                from pycocoevalcap.rouge.rouge import Rouge
                value,rows=Rouge().compute_score(gts,res)
            elif name=='METEOR':value,rows=meteor_score(gts,res)
            else:value,rows=spice_score(gts,res)
            metrics[name]=float(value)
            for i,v in zip(gts,rows):per[i][name]=float(v)
        if any(not math.isfinite(v) for v in metrics.values()):raise FloatingPointError('Nonfinite metric')
        return metrics,per
