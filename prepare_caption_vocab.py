import argparse
import json
from pathlib import Path
from grsf.data import build_vocab

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--min-count',type=int,default=5)
    a=p.parse_args()
    if a.min_count < 1: p.error('min-count must be positive')
    vocab=build_vocab(a.root/'datasets/coco/dataset_coco.json',a.min_count)
    out=a.root/'data/caption_vocab_v2.json'; out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        if json.loads(out.read_text(encoding='utf-8')) != vocab:
            raise ValueError('Existing vocabulary differs; archive it explicitly first')
        print('Already matches:',out); return
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(vocab,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(out)
    print(out,'size=',len(vocab['tokens']))
if __name__=='__main__':main()
