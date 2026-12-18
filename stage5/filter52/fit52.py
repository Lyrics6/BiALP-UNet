"""Region verification learned exclusively on cross-fitted development predictions."""
from regions52 import *
from sklearn.ensemble import ExtraTreesClassifier
import sklearn,joblib
GRIDS=['aligned','native']
F52=D52/'models'
def read52(rid,g):
    d=C52/rid
    rec=get(d/'regions.json')
    assert rec['sig']['code']==sha(D52/'regions52.py') and rec[g]==sha(d/(g+'.npz'))
    with np.load(d/(g+'.npz')) as z:return dict(z)
def truth52(r,a,g):
    if g=='aligned':
        y,t=fx.prior.truth(r,a)
        f=a['fov']
        def expand(q):
            m=np.zeros_like(f)
            m[f]=q
            return m
        return expand(y),{k:expand(m) for k,m in t.items()},f
    with Image.open(r['image_path']) as im:shape=im.size
    f=raw_fov45(a,shape)
    masks={} if r['role']=='round_holdout' else dict(masks51(r))
    return np.logical_or.reduce(list(masks.values()))&f if masks else np.zeros_like(f),masks,f
def describe52(r,g):
    rid=r['image_id']
    assert r['role']=='lesion_dev'
    t=read52(rid,g)
    y,_,f=truth52(r,field44(rid),g)
    ids=t['ids']
    mask=y.ravel()[t['loc']]
    n=len(t['x'])
    t['size']=np.bincount(ids,minlength=n)
    t['tp']=np.bincount(ids[mask],minlength=n)
    t['positives']=int(y.sum())
    t['image']=rid
    return {k:v for k,v in t.items() if k not in ('loc','ids')}
def decisions52(t,prob,arm,cut):
    extra,a,b,protect=t['flags'].astype(bool).T
    veto=(a&('A' in arm))|(b&('B' in arm))
    restore=protect&('C' in arm)
    keep=np.where(extra,'C' in arm,(~veto)|restore)
    if 'D' in arm:keep&=prob>=cut
    return keep
def devstats52(rows,arm,cut):
    stats=[]
    for t in rows:
        pred=decisions52(t,t['prob'],arm,cut)
        size,h=t['size'],t['tp']
        orig=t['flags'][:,0]==0
        tp=int(h[pred].sum())
        area=int(size[pred].sum())
        removed=orig&~pred
        gt=t['positives']
        stats.append([2*tp/(gt+area),tp/gt,tp/max(1,area),int((pred&(h==0)).sum()),
                  int((removed&(h>0)).sum()),int((orig&(h>0)).sum()),h[removed].sum()/gt])
    arr=np.array(stats)
    res=dict(zip(['dice','recall','precision','unmatched','removed_positive','base_positive','removed_tp_rate'],arr.mean(0).tolist()))
    res['loss_regions']=float(arr[:,4].sum()/max(1,arr[:,5].sum()))
    return res
def probabilities52(net,t):
    if not len(t['x']):return np.empty(0)
    return net.predict_proba(t['x'])[:,1]
def train52():
    fx.prior.init()
    config51()
    F52.mkdir(parents=True,exist_ok=True)
    cfg=get(D45/'design.json')
    dev=ordered45()[:80]
    ids=[r['image_id'] for r in dev]
    assert ids==get(R45/'selection.json')['dev'] and len(set(ids))==80
    rules=dict(code=sha(__file__),features=sha(D52/'regions52.py'),cache=sha(D52/'development.json'),base=sha(R45/'selection.json'),
        dev=ids,heldout=cfg['heldout'],sklearn=sklearn.__version__,arms=KEYS52,design='ED and C-only components separately. A and B can remove ED components, C adds candidates and overrides A/B for supported vessel contacts. D final veto on any retained component. Region positive if >=10% of area annotated.',
        select='Same D cutoff for all arms and both grids. Maximize mean two-grid OOF Dice of D only, capped at 1 pp lost TP recall and 4% removed overlapping ED components on each grid. Primary arm maximizes mean OOF Dice at same caps, including baseline.')
    lock(D52/'protocol.json',rules)
    banks={}
    models={}
    for g in GRIDS:
        with ThreadPoolExecutor(3) as pool:rows=list(pool.map(lambda r:describe52(r,g),dev))
        banks[g]=rows
        names=next(t['names'].tolist() for t in rows if len(t['x']))
        models[g]=[]
        for j,held in enumerate(cfg['heldout']):
            train=[t for t in rows if t['image'] not in held and len(t['x'])]
            x=np.concatenate([t['x'] for t in train])
            y=np.concatenate([t['tp']>=.1*t['size'] for t in train])
            assert len(held)==20 and len(train)<=60
            clf=ExtraTreesClassifier(n_estimators=160,max_features=.65,min_samples_leaf=6,max_depth=12,random_state=521214+j,n_jobs=1)
            clf.fit(x,y)
            file=F52/(g+str(j)+'.joblib')
            if not file.exists():joblib.dump(clf,file,compress=3)
            else:assert np.allclose(clf.predict_proba(x),joblib.load(file).predict_proba(x))
            models[g].append(dict(file=file.name,digest=sha(file),ids=[t['image'] for t in train],n=len(x),positive=int(y.sum())))
            for t in rows:
                if t['image'] in held:
                    t['prob']=probabilities52(clf,t)
                    np.save(C52/t['image']/(g+'_oof.npy'),t['prob'])
            print(g,j,len(x),int(y.sum()))
    def compare(k,cut):
        stats={g:devstats52(rows,k,cut) for g,rows in banks.items()}
        quality=np.mean([v['dice'] for v in stats.values()])
        ok=all(v['removed_tp_rate']<=.01 and v['loss_regions']<=.04 for v in stats.values())
        return dict(grids=stats,eligible=ok,quality=float(quality))
    cuts=[i/100 for i in range(0,81,2)]
    grid=[dict(cut=c,**compare('D',c)) for c in cuts]
    cut=max((z for z in grid if z['eligible']),key=lambda z:(z['quality'],-z['cut']))['cut']
    scores={k:compare(k,cut) for k in KEYS52}
    primary=max((k for k in KEYS52 if scores[k]['eligible']),key=lambda k:scores[k]['quality'])
    lock(R52/'selection.json',dict(protocol=sha(D52/'protocol.json'),cut=cut,models=models,names=names,grid=grid,stats=scores,primary=primary))
    print('selected',cut,primary)
    for k,v in scores.items():print(k,round(v['quality'],5),v['eligible'],[(round(z['removed_tp_rate'],4),round(z['loss_regions'],4)) for z in v['grids'].values()])
if __name__=='__main__':train52()
