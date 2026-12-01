import argparse
from pathlib import Path
import torch
from grsf.inference import CaptionEngine,open_image
from grsf_eval.runtime import write_json

def main():
    p=argparse.ArgumentParser(description='Caption a new JPEG/PNG without COCO caches')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--image',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--reltr-checkpoint',type=Path);p.add_argument('--clip-model')
    p.add_argument('--num-beams',type=int,default=2);p.add_argument('--length-penalty',type=float,default=.8)
    p.add_argument('--max-tokens',type=int,default=31);p.add_argument('--save-debug',action='store_true')
    a=p.parse_args()
    if a.out_dir.exists():raise FileExistsError(a.out_dir)
    engine=CaptionEngine(a.checkpoint,a.root/'RelTR',a.reltr_checkpoint or a.root/'RelTR/ckpt/checkpoint0149.pth',a.device,a.clip_model)
    result,g,aux,visual=engine.caption(open_image(a.image),a.num_beams,a.length_penalty,a.max_tokens)
    a.out_dir.mkdir(parents=True);write_json(a.out_dir/'caption.json',result)
    if a.save_debug:
        torch.save(dict(graph=g,visual=visual,aux={k:v.cpu() if torch.is_tensor(v) else v for k,v in aux.items()}),a.out_dir/'debug.pt')
    print(result)
if __name__=='__main__':main()
