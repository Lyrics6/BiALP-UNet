"""Single-image inference with the official full alignment and phase 3 background."""
from score import settings,scores
from phase3 import *
from upstream_adapter import Upstream
import argparse
def verify_model():
    verify_assets(True)
    spec=get(OUT/'design.json')
    assert spec['base']==sha(MANIFEST)
    for key,value in spec['code'].items():
        if sha(OUT/key)!=value:raise RuntimeError('Updated experiment file: '+key)
    sel=get(MODEL/'selection.json')
    assert sel['calibration']==sha(MODEL/'calibration.json') and sel['design']==sha(OUT/'design.json')
    return sel['method']

def score_output(result,f,q,noise):
    data=dict(fov=f,**{k:x[f] for k,x in result['raw'].items()})
    maps=scores(data,noise)
    ratios={}
    for k,x in maps.items():
        img=np.zeros(f.shape,'f')
        img[f]=x/q[k]
        ratios[k]=img
    return ratios
def heat(z,f):
    v=cv2.applyColorMap(np.uint8(np.clip(z*127.5,0,255)),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
    v[~f]=0
    return v

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--image',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--device',choices=['cpu','cuda'])
    args=cli.parse_args()
    dest=args.output
    if dest.exists() and any(dest.iterdir()):cli.error('Choose a new or empty directory')
    chosen=verify_model()
    threadpool_limits(1)
    a=Upstream(device=args.device).run(args.image)
    c=aligned_quality(a,a['center_decision'],REF)
    pca=AdaptivePCA()
    out=pca.predict(a,c)
    f=a['fov']
    q,noise=settings()
    ratios=score_output(out,f,q,noise)
    pred=ratios[chosen]>1
    assert not pred[~out['valid']].any()
    dest.mkdir(exist_ok=True,parents=True)
    for name,img in [('input',c['rgb']),('global',out['global_rgb']),('local',out['local']),('background',out['background']),
                     ('context',out['context']*255),('global_weight',out['global_weight']*255),('guard',out['guard']*255),
                     ('valid',out['valid']*255),('candidate',pred*255),('response',heat(ratios[chosen],f))]:
        x=np.uint8(np.rint(np.clip(img,0,255)))
        x[~f]=0
        Image.fromarray(x).save(dest/(name+'.png'))
    np.savez_compressed(dest/'analysis.npz',centers=a['centers'],matrix=a['matrix'],fov=f,valid=out['valid'],
        background=out['background'],context=out['context'],global_weight=out['global_weight'],guard=out['guard'],
        candidate=pred,**ratios)
    meta=dict(source_sha256=sha(args.image),selection=sha(MODEL/'selection.json'),method=chosen,model=sha(MODEL/'local.npz'),
        base=a['basic_version'],centers=a['centers'].tolist(),review=a['center_review_reasons'],coverage=float(out['valid'][f].mean()),
        low_context_fraction=float((out['context'][f]<.25).mean()),candidate_fraction=float(pred[f].mean()),
        archive=sha(dest/'analysis.npz'),thresholds=q)
    save(dest/'summary.json',meta)
    print(chosen,dest,meta['coverage'],meta['candidate_fraction'])
if __name__=='__main__':main()
