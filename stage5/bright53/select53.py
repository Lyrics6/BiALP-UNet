"""Thresholds use only 80 development images. Keep every 5.2 balanced pixel."""
from infer53 import *
MODES53=['standard','strict','dice']
def read53(r,g):
    rid=r['image_id']
    d=C53/rid
    fp=d/(g+'.npz')
    rec=get(d/'ready.json')
    assert rec['sig']['design']==sha(D53/'design.json') and rec[g]==sha(fp)
    with np.load(fp) as z:t=dict(z)
    a=field44(rid)
    y,labels,f=truth52(r,a,g)
    assert f.ravel()[t['idx']].all() and f.ravel()[t['base']].all()
    base=np.zeros_like(f)
    base.ravel()[t['base']]=True
    assert not base.ravel()[t['idx']].any()
    return a,t,y,labels,f,base
def objects53(m,f,t):
    n,ids,stat,_=cv2.connectedComponentsWithStats(np.uint8(m))
    size=np.bincount(ids[f&m],minlength=n)
    valid=np.flatnonzero(size)
    scale=2*np.sqrt(stat[:,4]/np.pi)*960/max(m.shape)
    hits=np.bincount(ids.ravel()[t['base']],minlength=n)
    ix=ids.ravel()[t['idx']]
    return [(int(j),int(size[j]),int(hits[j]),float(scale[j]),np.flatnonzero(ix==j)) for j in valid]
def above53(z):
    return np.bincount(z,minlength=1002)[::-1].cumsum()[::-1][101:]
def curve53(r):
    assert r['role']=='lesion_dev'
    rows=[]
    for g in GRIDS:
        _,t,y,labels,f,base=read53(r,g)
        gt=int(y.sum())
        neg=int(f.sum())-gt
        ypos=y.ravel()[t['idx']]
        bt=int(base[y].sum())
        area=len(t['base'])
        objects=[] if g=='aligned' else [q for q in objects53(labels['EX'],f,t) if q[3]<=3]
        curves=[]
        for k,z in responses53(t):
            tp=above53(z[ypos])
            fp=above53(z[~ypos])
            dice=2*(tp+bt)/(gt+area+tp+fp)
            assert len(dice)==len(CUTS53)
            curves.append([dice,fp/neg])
        rows.append(curves)
    small=[]
    for k,z in responses53(t):
        limits=[]
        for j,size,hit,diam,ids in objects:
            need=(size+3)//4-hit
            # A component is 25% covered iff the required order statistic exceeds the cut.
            if need<=0:limits.append(1001)
            elif need>len(ids):limits.append(0)
            else:limits.append(int(np.partition(z[ids],-need)[-need]))
        small.append(above53(np.array(limits,dtype='i')))
    return np.asarray(rows),np.asarray(small),len(objects)
def select53():
    fx.prior.init()
    policy=protocol53()
    dev=ordered45()[:80]
    ids=[r['image_id'] for r in dev]
    assert ids==get(D52/'protocol.json')['dev'] and len(set(ids))==80
    start=time.monotonic()
    def waitrow(r):
        while not (C53/r['image_id']/'ready.json').exists():
            if time.monotonic()-start>900:raise TimeoutError(r['image_id'])
            time.sleep(2)
        return curve53(r)
    with ThreadPoolExecutor(3) as pool:curves,small,counts=zip(*pool.map(waitrow,dev))
    means=np.mean(curves,0)
    dice=means[:,:,0,:].mean(0)
    rates=means[:,:,1,:].max(0)
    small=np.sum(small,0)
    cfg=dict(dev=ids,design=sha(D53/'design.json'),model=sha(M53/'net.pt'),code=sha(__file__),
        tiny_ex=sum(counts),base_dice=float(dice[0,-1]),base_covered25=int(small[0,-1]),cuts={},performance={})
    for m in MODES53:
        cfg['performance'][m]={}
        cfg['cuts'][m]={}
        for j,k in enumerate(ARMS53):
            if m=='dice':pos=len(CUTS53)-1-int(np.argmax(dice[j,::-1]))
            else:
                cap=policy['budget' if m=='standard' else 'strict']
                pos=int(np.flatnonzero(rates[j]<=cap)[0])
            cfg['cuts'][m][k]=int(CUTS53[pos])
            cfg['performance'][m][k]=dict(mean_dice=float(dice[j,pos]),aligned_dice=float(means[0,j,0,pos]),native_dice=float(means[1,j,0,pos]),
                extra_fpr=float(rates[j,pos]),covered25=int(small[j,pos]))
    scores=cfg['performance']['standard']
    best=max(v['mean_dice'] for v in scores.values())
    eligible=[k for k in scores if scores[k]['mean_dice']>=max(best-.005,cfg['base_dice'])]
    cfg['primary']=max(eligible,key=lambda k:(scores[k]['covered25'],scores[k]['mean_dice'])) if eligible else 'base'
    lock(R53/'selection.json',cfg)
    print(cfg['primary'],cfg['tiny_ex'],cfg['base_covered25'],cfg['base_dice'])
    for k,rec in scores.items():print(k,cfg['cuts']['standard'][k],round(rec['mean_dice'],5),rec['covered25'])
if __name__=='__main__':select53()
