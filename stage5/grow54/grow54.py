"""Label-free hysteresis on a sparse pixel lattice. All masks are on their original grid."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'tiny531'))
from eval531 import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D54=Path(__file__).resolve().parent
CACHE54=D54/'cache'
RES54=D54/'results'
for folder in [CACHE54,RES54]:folder.mkdir(exist_ok=True)
HIGH={'AC':450,'C':402,'BC':484}
LOW={'edge':[776,732,672,600],'bright':[930,904,864,800],'spot':[440,425,400,365]}
GATES=['open','C','BC','either','both']
def design54():
    cfg=check531()
    assert all(cfg['cuts']['standard'][k]==q for k,q in HIGH.items())
    assert get(R45/'selection.json')['cuts']['ED']==804
    policy=dict(source=sha(OUT/'selection.json'),network=sha(NET/'net.pt'),code=sha(__file__),
        main='AC',controls=['C','BC'],high=HIGH,low=LOW,gates=GATES,budget=.00030,dev=cfg['dev'],
        procedure='Hysteresis over 8-neighbours. Seed masks are frozen. Edge and bright grow from retained ED and V seeds. Spot grows from AC with optional C/BC corroboration at weak pixels. No cross-branch propagation. Choose independently on 80 development images then test unions. Within each branch and overall, require mean Dice on each grid at least AC and mean increase in FPR <= 0.00030 on each grid. Maximize average Dice over both grids then tiny EX quarter coverage then lower FPR. Keep AC if no eligible gain. No tuning on 116 review images.')
    lock(D54/'design.json',policy)
    return policy
class Lattice:
    def __init__(self,idx,shape):
        self.n=len(idx)
        h,w=shape
        xx=idx%w
        r=[];c=[]
        for dy,dx in [(0,1),(1,-1),(1,0),(1,1)]:
            dest=idx+w*dy+dx
            loc=np.searchsorted(idx,dest)
            ok=np.flatnonzero((xx+dx>=0)&(xx+dx<w)&(loc<len(idx)))
            src=ok[idx[loc[ok]]==dest[ok]]
            r.append(src.astype('i'));c.append(loc[src].astype('i'))
        self.u,self.v=np.concatenate(r),np.concatenate(c)
    def labels(self,include):
        ok=include[self.u]&include[self.v]
        mat=csr_matrix((np.ones(int(ok.sum()),np.uint8),(self.u[ok],self.v[ok])),shape=(self.n,self.n))
        return connected_components(mat,directed=False)
    def grow(self,seed,weak):
        # Keep only weak components with a path to a high seed.
        if not seed.any() or not (weak&~seed).any():return seed.copy()
        n,lab=self.labels(seed|weak)
        good=np.zeros(n,bool)
        good[lab[seed]]=True
        return good[lab]
def signals54(t,ed,f):
    assert ed.shape==f.shape
    scores={k:s for k,s in responses531(t) if k in HIGH}
    v=np.rint(1000*t['x'][:,0].astype('f')).astype('i2')
    prior=t['base']
    possible=(scores['AC']>min(LOW['spot']))|(v>min(LOW['bright']))|(scores['C']>HIGH['C'])|(scores['BC']>HIGH['BC'])
    # Do not grow directly into ED pixels removed by 5.2.
    edge=np.flatnonzero((ed>min(LOW['edge']))&(ed<=804)&f)
    idx=np.unique(np.concatenate([prior,t['idx'][possible],edge])).astype('i')
    assert f.ravel()[idx].all()
    old=np.zeros(len(idx),bool)
    old[np.searchsorted(idx,prior)]=True
    ix=np.searchsorted(idx,t['idx'][possible])
    def project(z):
        r=np.zeros(len(idx),np.int16)
        r[ix]=z[possible]
        return r
    a,c,b=[project(scores[k]) for k in ['AC','C','BC']]
    e=ed.ravel()[idx]
    vv=project(v)
    ac=old|(a>450)
    refc=old|(c>402)
    refb=old|(b>484)
    graph=Lattice(idx,f.shape)
    masks=dict(AC=ac,C=refc,BC=refb,prior=old)
    # Edge uses ED high seeds retained in the 5.3 V baseline. Bright uses the
    # prior as the high mask. Both can only add pixels connected to their seeds.
    for i,l in enumerate(LOW['edge']):
        masks['edge'+str(i)]=ac|graph.grow(old&(e>804),(e>l)&(e<=804))
    for i,l in enumerate(LOW['bright']):
        masks['bright'+str(i)]=ac|graph.grow(old,vv>l)
    for i,l in enumerate(LOW['spot']):
        weak=a>l
        votes=dict(open=np.ones_like(ac),C=refc,BC=refb,either=refc|refb,both=refc&refb)
        for k,vote in votes.items():
            masks[k+str(i)]=graph.grow(ac,weak&vote)
        masks['flat'+str(i)]=ac|weak
    # A negative control releases the same thresholds without the seed restriction.
    for i,l in enumerate(LOW['bright']):masks['rawV'+str(i)]=ac|(vv>l)
    for i,l in enumerate(LOW['edge']):masks['rawE'+str(i)]=ac|((e>l)&(e<=804))
    assert all(np.all(v[ac]) for k,v in masks.items() if k not in ['prior','C','BC'])
    return idx,masks
def ed54(rid,a,g):
    if g=='native':
        fp=C52/rid/'ed.npy'
        assert get(C52/rid/'cache.json')['ed']==sha(fp)
        return np.load(fp)
    fp=C45/rid/'scores.npy'
    assert get(C45/rid/'scores.json')['value']==sha(fp)
    z=np.full(a['fov'].shape,-32768,'i2')
    z[a['fov']]=np.load(fp)[KEYS45.index('ED')]
    return z
def prepare54(r):
    rid=r['image_id']
    d=CACHE54/rid
    d.mkdir(exist_ok=True)
    path=d/'ready.json'
    sig=dict(photo=r['sha256'],design=sha(D54/'design.json'),source=sha(CACHE/rid/'signals.json'),ed=sha(C52/rid/'cache.json'),scores=sha(C45/rid/'scores.json'))
    if path.exists():
        assert get(path)['sig']==sig
        return
    rec=dict(sig=sig)
    a=field44(rid)
    for g in GRIDS:
        fp=CACHE/rid/(g+'.npz')
        assert sha(fp)==get(CACHE/rid/'signals.json')[g]
        with np.load(fp) as z:t=dict(z)
        ed=ed54(rid,a,g)
        f=a['fov'] if g=='aligned' else raw_fov45(a,ed.shape[::-1])
        idx,masks=signals54(t,ed,f)
        dest=d/(g+'.npz')
        np.savez(dest,idx=idx,keys=np.array(list(masks)),bits=np.packbits(np.stack(list(masks.values())),axis=1))
        rec[g]=sha(dest)
    save(path,rec)
if __name__=='__main__':
    policy=design54()
    rows=ordered45()
    assert [r['image_id'] for r in rows[:80]]==policy['dev']
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(prepare54,rows),1):
            if i%20==0 or i==1:print(i,round(time.monotonic()-start,1))
    print('done')
