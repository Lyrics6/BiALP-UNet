"""Compare all four modes on one original photograph without reading any labels."""
from detector import *
import argparse

def configuration():
    assert verify_model()=='detail'
    cfg=get(HERE/'selection.json')
    spec=get(HERE/'design.json')
    assert cfg['protocol']==sha(HERE/'design.json') and spec['code']==sha(HERE/'detector.py')
    assert cfg['thresholds']==sha(HERE/'thresholds.json') and spec['base']==sha(MODEL/'selection.json')
    return cfg['methods']

def maps(data,methods):
    return {k:combine(data,*p['weights'])/p['cut'] for k,p in methods.items()}

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--image',required=True,type=Path)
    cli.add_argument('--output',required=True,type=Path)
    cli.add_argument('--device',choices=['cuda','cpu'])
    args=cli.parse_args()
    dest=args.output
    if dest.exists() and any(dest.iterdir()):cli.error('Select a new or empty directory')
    methods=configuration()
    threadpool_limits(1)
    a=Upstream(device=args.device).run(args.image)
    c=aligned_quality(a,a['center_decision'],REF)
    pca=ExposedPCA()
    raw,z,bg,gate=signals(pca,a,c)
    f=a['fov']
    data=scale_signals({k:v[f] for k,v in raw.items()},f,*settings())
    ratios=maps(data,methods)
    from separate import ratios as independent,EXTRA
    sep=get(EXTRA/'selection.json')
    assert sep['design']==sha(EXTRA/'design.json') and get(EXTRA/'design.json')['code']==sha(HERE/'separate.py')
    independent_values=independent(data,methods,sep['cut'])
    for name in ('dark','both'):
        ratios['separate_'+name]=independent_values[name]
    dest.mkdir(exist_ok=True,parents=True)
    def image(name,arr):
        y=np.uint8(np.rint(np.clip(arr,0,255)))
        y[~f]=0
        Image.fromarray(y).save(dest/(name+'.png'))
    image('input',c['rgb'])
    image('background',z['background'])
    image('protected_target',bg)
    image('gate',gate*255)
    image('dark_signal',heat(full(data['dark'],f),f))
    image('valid',z['valid']*255)
    rec={}
    masks={}
    for k,v in ratios.items():
        if k.startswith('separate_'):
            mask=full(v>1,f)
        else:
            values=combine(data,*methods[k]['weights'])
            mask=full(values>methods[k]['cut'],f)
        masks[k]=mask
        assert not mask[~z['valid']].any()
        image(k+'_mask',mask*255)
        image(k+'_heat',heat(full(v,f),f))
        rec[k]=dict(pixels=int(mask.sum()),fraction=float(mask[f].mean()),max_ratio=float(v.max()))
    np.savez_compressed(dest/'analysis.npz',matrix=a['matrix'],centers=a['centers'],fov=f,valid=z['valid'],
        gate=gate,background=z['background'],protected_target=bg,**{k:full(v,f) for k,v in ratios.items()},
        **{k+'_mask':x for k,x in masks.items()})
    save(dest/'summary.json',dict(input_sha256=sha(args.image),selection=sha(HERE/'selection.json'),base=a['basic_version'],
        centers=a['centers'].tolist(),review=a['center_review_reasons'],arms=rec,settings=methods,archive=sha(dest/'analysis.npz'),
        separate_cut=sep['cut'],separate_selection=sha(EXTRA/'selection.json')))
    print(dest,rec)
if __name__=='__main__':main()
