from signals531 import *
MODES=['standard','strict']
def read531(r,g):
    d=CACHE/r['image_id']
    start=time.monotonic()
    while not (d/'signals.json').exists():
        if time.monotonic()-start>500:raise TimeoutError(d)
        time.sleep(1)
    rec=get(d/'signals.json')
    path=d/(g+'.npz')
    assert rec['sig']['design']==sha(ROOT/'design.json') and rec[g]==sha(path)
    with np.load(path) as z:t=dict(z)
    a=field44(r['image_id'])
    y,labels,f=truth52(r,a,g)
    base=np.zeros_like(f)
    base.ravel()[t['base']]=True
    assert (base<=f).all() and not base.ravel()[t['idx']].any()
    return a,t,y,labels,f,base
def dev_curve(r):
    assert r['role']=='lesion_dev'
    curves=[]
    for g in GRIDS:
        _,t,y,labels,f,base=read531(r,g)
        gt=int(y.sum())
        neg=int(f.sum())-gt
        tp=int(base[y].sum())
        pos=y.ravel()[t['idx']]
        if g=='native':
            objects=[q for q in objects53(labels['EX'],f,t) if q[3]<=3]
        scores=[]
        for k,z in responses531(t):
            add=above53(z[pos])
            bad=above53(z[~pos])
            scores.append([2*(tp+add)/(gt+len(t['base'])+add+bad),bad/neg])
        curves.append(scores)
    details=[]
    for k,z in responses531(t):
        hits=[];quarter=[]
        for j,n,h,diam,loc in objects:
            hits.append(1001 if h else (int(z[loc].max()) if len(loc) else 0))
            need=(n+3)//4-h
            quarter.append(1001 if need<=0 else (int(np.partition(z[loc],-need)[-need]) if need<=len(loc) else 0))
        details.append([above53(np.array(a,'i')) for a in (hits,quarter)])
    return np.asarray(curves),np.asarray(details),len(objects)
def choose531():
    policy=design531()
    fx.prior.init()
    rows=ordered45()[:80]
    assert [r['image_id'] for r in rows]==get(R53/'verifier_selection.json')['dev']
    with ThreadPoolExecutor(3) as pool:curves,details,num=zip(*pool.map(dev_curve,rows))
    means=np.mean(curves,0)
    dice=means[:,:,0].mean(0)
    rates=means[:,:,1].max(0)
    small=np.sum(details,0)
    base=float(dice[0,-1])
    assert sum(num)==886 and small[0,1,-1]==157 and abs(base-get(R53/'verifier_selection.json')['performance']['standard']['mean_dice'])<1e-8
    cfg=dict(code=sha(__file__),design=sha(ROOT/'design.json'),dev=[r['image_id'] for r in rows],
        tiny=sum(num),base=dict(dice=base,hits=int(small[0,0,-1]),quarter=int(small[0,1,-1])),cuts={},performance={})
    for mode in MODES:
        cap=policy['budget' if mode=='standard' else 'strict']
        cuts=cfg['cuts'][mode]={}
        perf=cfg['performance'][mode]={}
        for j,k in enumerate(METHODS):
            i=int(np.flatnonzero(rates[j]<=cap)[0])
            cuts[k]=int(CUTS53[i])
            perf[k]=dict(dice=float(dice[j,i]),aligned=float(means[0,j,0,i]),native=float(means[1,j,0,i]),extra_fpr=float(rates[j,i]),
                         hits=int(small[j,0,i]),quarter=int(small[j,1,i]))
    perf=cfg['performance']['standard']
    best=max(q['dice'] for q in perf.values())
    eligible=[k for k in METHODS if perf[k]['dice']>=max(base,best-.005)]
    cfg['primary']=max(eligible,key=lambda k:(perf[k]['quarter'],perf[k]['hits'],perf[k]['dice'])) if eligible else 'base'
    print('selection',cfg['primary'],cfg['base'])
    for k,p in perf.items():print(k,cfg['cuts']['standard'][k],round(p['dice'],5),p['hits'],p['quarter'])
    lock(OUT/'selection.json',cfg)
if __name__=='__main__':choose531()
