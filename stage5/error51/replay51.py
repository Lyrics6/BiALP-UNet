"""Produce original resolution ED masks without looking at validation labels."""
from pathlib import Path
import sys
D51=Path(__file__).resolve().parent
sys.path.insert(0,str(D51.parents[1]/'unet_stage4/fusion45'))
from native45 import *
R51=D51/'results'
N51=D51/'native'
def cases51():
    rr=[r for r in ordered45() if r['role']!='lesion_dev']
    assert len(rr)==116 and len(set(r['sha256'] for r in rr))==116
    return rr
def config51():
    cfg=get(R45/'selection.json')
    assert cfg['primary']=='ED' and cfg['cuts']['ED']==804
    assert cfg['models']==[sha(MODELS45/str(j)/'model.pt') for j in range(4)]
    assert cfg['design']==sha(D45/'design.json')
    assert cfg['inference']==sha(D45/'infer45.py') and cfg['code']==sha(D45/'score45.py')
    assert get(R45/'micro.json')['code']==get(R45/'normal.json')['code']==sha(D45/'native45.py')
    assert get(D45/'verification.json')['summary']==sha(R45/'summary.json')
    return cfg
def replay51():
    cfg=config51()
    torch.set_num_threads(2)
    nets=selected45([load45(j,'cuda') for j in range(4)],['ED'])
    gate=model('cuda')
    N51.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    done=[]
    for i,r in enumerate(cases51(),1):
        rid=r['image_id']
        p=N51/(rid+'.png')
        meta=p.with_suffix('.json')
        sig=dict(id=rid,image=r['sha256'],selection=sha(R45/'selection.json'),native=sha(D45/'native45.py'),code=sha(__file__))
        if not meta.exists():
            a=field44(rid)
            shape,values=raw_maps45(r,gate)
            mask=dense45(a,features45(rid),values,shape,nets,['ED'],cfg,'cuda')['ED']
            assert mask.shape==shape[::-1]
            Image.fromarray(np.uint8(mask)*255).save(p,compress_level=1)
            save(meta,dict(sig=sig,mask=sha(p),pixels=int(mask.sum())))
        rec=get(meta)
        assert rec['sig']==sig and rec['mask']==sha(p)
        done.append(rec)
        if i==1 or i%10==0:print(i,rid,round(time.monotonic()-start,1))
    lock(R51/'replay.json',done)
    print('done',len(done))
if __name__=='__main__':replay51()
