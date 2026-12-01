import argparse
from grsf_eval.metrics import CaptionScorer,scorer_metadata

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--metrics',choices=['cider','core','full'],default='core')
    p.add_argument('--download-spice',action='store_true',help='Download official Stanford resources needed by SPICE')
    p.add_argument('--spice-zip',help='Original Stanford CoreNLP full 2015-12-09 ZIP already downloaded')
    a=p.parse_args()
    if a.download_spice or a.spice_zip:
        from grsf_eval.spice_setup import install_spice
        install_spice(a.spice_zip)
    print(scorer_metadata())
    refs={1:['A cat sits on a mat.','A cat is sitting on the mat.'],
          2:['Two dogs run in a field.','Dogs are running outside.'],
          3:['A man rides a bicycle.','A person riding a bike.']}
    preds=[dict(image_id=i,caption=v[0]) for i,v in refs.items()]
    metrics,_=CaptionScorer(refs).score(preds,a.metrics)
    print('PASS scorer fixtures (not research results):',metrics)
if __name__=='__main__':main()
