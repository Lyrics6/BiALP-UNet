"""Replay ED from held-out folds on development and the unchanged ensemble on evaluation images."""
from pathlib import Path
import sys
D52=Path(__file__).resolve().parent
sys.path.insert(0,str(D52.parent/'error51'))
from measure51 import *
R52=D52/'results'
C52=D52/'cache'
KEYS52=['base']+[''.join(p) for n in range(1,5) for p in combinations('ABCD',n)]
def prepare52():
    cfg=config51()
    torch.set_num_threads(2)
    nets=selected45([load45(j,'cuda') for j in range(4)],['ED'])
    gate=model('cuda')
    start=time.monotonic()
    done=[]
    for i,r in enumerate(ordered45(),1):
        rid=r['image_id']
        d=C52/rid
        folds=get(C45/rid/'scores.json')['sig']['folds']
        assert len(folds)==(1 if r['role']=='lesion_dev' else 4)
        for j in folds:assert rid not in get(MODELS45/str(j)/'done.json')['ids']
        sig=dict(id=rid,folds=folds,image=r['sha256'],code=sha(__file__),selection=sha(R45/'selection.json'),native=sha(D45/'native45.py'))
        fp=d/'cache.json'
        if not fp.exists():
            a=field44(rid)
            shape,values=raw_maps45(r,gate)
            f=raw_fov45(a,shape)
            with torch.inference_mode():
                z=query45(a,features45(rid),values,shape,np.nonzero(f),[nets[j] for j in folds],'cuda')[0]
            scores=np.full(f.shape,-32768,np.int16)
            scores[f]=z
            if len(folds)==4:
                with Image.open(N51/(rid+'.png')) as im:assert np.array_equal(scores>804,np.asarray(im)>0)
            d.mkdir(exist_ok=True,parents=True)
            np.save(d/'ed.npy',scores)
            np.savez(d/'experts.npz',**{k:v.astype('float16') for k,v in zip('UDE',values)})
            save(fp,dict(sig=sig,ed=sha(d/'ed.npy'),experts=sha(d/'experts.npz')))
        rec=get(fp)
        assert rec['sig']==sig and rec['ed']==sha(d/'ed.npy') and rec['experts']==sha(d/'experts.npz')
        done.append(rec)
        if i==1 or i%10==0:print(i,rid,round(time.monotonic()-start,1))
        if i==80:lock(D52/'development.json',done)
    lock(D52/'manifest.json',done)
    print('done',len(done))
if __name__=='__main__':prepare52()
