"""Shared paths and normalization. Keep the 6.2 and 6.3 assets read-only."""
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'experiments63'))
from inputs63 import *
KINDS=['HE','SE','EX','MA']
FIT=ROWS[:359]
assert len([r for r in FIT if r['role']=='TJ'])==60
def image16(r):
    k=r['key']
    a=np.load(CACHE/(k+'.npy'))
    return np.concatenate([a[:,:,:8],np.load(DATA/(k+'.npy'))],2),a[:,:,10],get(CACHE/(k+'.json'))['box']
def labels(r):
    if r['role']=='TJ':
        with Image.open(r['ann']) as f:a=np.array(f)
        return [a==j for j in [2,4,1,3]]
    return [mask_at(r['ann'][k]) for k in KINDS]
def build(r):
    key=r['key']
    if isinstance(r['ann'],dict):
        assert all(sha(r['ann'][k])==r['msha'][k] for k in KINDS)
    else:assert sha(r['ann'])==r['msha']
    ls=labels(r)
    z=np.zeros((512,512,4),'u1')
    x,y,w,h=get(CACHE/(key+'.json'))['box']
    loc=[]
    for j,m in enumerate(ls):
        z[y:y+h,x:x+w,j]=np.clip(cv2.resize(m.astype('f'),(w,h),interpolation=cv2.INTER_AREA)*[320,320,420,750][j],0,255)
        yy,xx=np.where(z[:,:,j]>25)
        ids=np.linspace(0,max(0,len(xx)-1),min(len(xx),80),dtype=int)
        loc.append(np.stack([xx[ids],yy[ids]],1).tolist())
    np.save(P/'targets'/(key+'.npy'),z)
    return loc
if __name__=='__main__':
    (P/'targets').mkdir(exist_ok=True)
    assert sha(H/'split.json')==get(OUT/'features.json')['split']
    assert len(set(r['digest'] for r in ROWS))==475
    with ThreadPoolExecutor(4) as pool:
        loc=list(pool.map(build,FIT))
    dump(P/'locations.json',dict(loc=loc,split=sha(H/'split.json'),source=sha(__file__)))
    print('prepared',len(loc),[sum(bool(z[j]) for z in loc) for j in range(4)])

