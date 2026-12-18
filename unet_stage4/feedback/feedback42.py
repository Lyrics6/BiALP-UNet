"""Image-only second pass. Global and local weight switches are independent."""
from aligned42 import *
from types import SimpleNamespace
KEYS=['base','global','local','both']
def init():
    global pca,params
    sg.bridge.threadpool_limits(1)
    torch.set_num_threads(1)
    pca=sg.dt.ExposedPCA()
    params=sg.bridge.settings()
def freeze():
    fx.config()
    assert sg.bridge.verify_model()=='detail'
    lock(HERE/'design.json',dict(recipe=sha(__file__),base=sha(A/'selection.json'),first=sha(A/'guided/net.pt'),
      folds=sha(HERE/'folds.json'),context=sha(HERE/'aligned42.py'),phase3=sha(sg.dt.__file__),encoding=sha(A/'signals.py'),
      weights='Smoothstep on initial raw12 from .30 to .75. 3x3 maximum + local Gaussian, tempered for optic disc, repaired pixels and edge. Retain >=10% of input weight. One update only.',
      arms=KEYS+['trained'],reuse='Fixed 0.70 plus identical threshold grid on development 80 only. Separate 40,44,32. Second training uses combined OOF inputs regardless of results.',
      quality='Compare normal RGB MAE, synthetic spots at fixed geometry, detail PCA candidates and masked network overlays. Never use lesion labels in weights or prediction.'))
def multiplier(a,score):
    f=a['fov']
    v=np.zeros_like(f,dtype='f')
    v[f]=score
    p=np.clip((v-.30)/.45,0,1)
    p=p*p*(3-2*p)
    expansion=cv2.dilate(p,np.ones((3,3),np.uint8))
    p=.64*p+.36*sg.dt.gauss(expansion,.95)
    protect=(1-.80*np.exp(-.5*(sg.dt.OD/37)**2))*(1-.50*sg.dt.gauss(a['repair_mask'].astype('f'),1.5))
    protect*=np.clip((sg.dt.border(f)-1)/14,0,1)
    weight=(1-.90*p*protect).astype('f')
    assert weight.min()>=.09999 and weight.max()<=1 and np.isfinite(weight).all()
    return weight
def encode(a,c,z,shape):
    facade=SimpleNamespace(predict=lambda *args:z)
    fn=FunctionType(sg.make.__code__,dict(sg.__dict__,model=facade,params=params))
    signals,extra=fn(a,c,shape,None,False)
    return signals['base'],extra
def rebuild(a,c,first,keys,baseline_global=None):
    gain=multiplier(a,first)
    modified=dict(c,weights=c['weights']*gain)
    globs={}
    if baseline_global is not None:globs[False]=baseline_global
    local_cache={}
    def cached_blind(rgb,conf,size,params,outer=False):
        k=(size,outer)
        if k not in local_cache:local_cache[k]=sg.dt.blind(rgb,conf,size,params,outer)
        return local_cache[k]
    compute=FunctionType(sg.dt.ExposedPCA.predict.__code__,dict(sg.dt.__dict__,blind=cached_blind))
    for use_local in [False,True]:
        local_cache.clear()
        for use_global in [False,True]:
            k=('both' if use_global else 'local') if use_local else ('global' if use_global else 'base')
            if k not in keys:continue
            if use_global not in globs:
                w=modified['weights'] if use_global else c['weights']
                globs[use_global]=pca.global_model.fit(c['rgb'],w,c['geometry'])
            z=compute(pca,a,modified if use_local else c,globs[use_global])
            yield k,z
            del z
def first_score(r,a,shape):
    rid=r['image_id']
    if r['role']=='fit':
        d=HERE/'oof'/rid
        stamp=get(d/'stamp.json')
        fold=stamp['fold']
        assert stamp['source']==r['sha256'] and stamp['score']==sha(d/'score.npy')
        assert rid in get(HERE/'folds.json')['held_out'][fold] and rid not in get(HERE/('fold'+str(fold))/'split.json')['ids']
        assert stamp['weights']==sha(HERE/('fold'+str(fold))/'guided/net.pt')
        w,h=shape
        info=resize_info(np.empty((h,w),np.uint8))
        return map_to_field(np.load(d/'score.npy'),info,shape,a['matrix'],a['fov'])
    d=A/'maps'/rid
    stamp=get(d/'guided.json')
    assert stamp['value']==sha(d/'guided.npy') and stamp['sig']['weights']==sha(A/'guided/net.pt')
    assert stamp['sig']['image']==r['sha256']
    return np.load(d/'guided.npy')
def calc(r):
    fit=r['role']=='fit'
    rid=r['image_id']
    dest=HERE/('training' if fit else 'context')/rid
    dest.mkdir(parents=True,exist_ok=True)
    identity=dict(source=r['sha256'],design=sha(HERE/'design.json'))
    if (dest/'stamp.json').exists():
        meta=get(dest/'stamp.json')
        assert meta['identity']==identity
        for k,h in meta['files'].items():assert h==sha(dest/k)
        return meta
    a,c,shape=fetch(r)
    f=a['fov']
    first=first_score(r,a,shape)
    assert len(first)==f.sum()
    gain=multiplier(a,first)[f]
    meta=dict(identity=identity,files={},drop=float((1-gain).mean()),strong=float((gain<.5).mean()),quality={})
    def store(name,v):
        np.save(dest/name,v)
        meta['files'][name]=sha(dest/name)
    if fit:
        k,z=next(rebuild(a,c,first,['both']))
        score,v=encode(a,c,z,shape)
        store('guided.npy',v)
        meta['oof']=sha(HERE/'oof'/rid/'stamp.json')
    else:
        with np.load(H/'inference'/rid/'reference.npz') as ref:
            assert np.array_equal(a['matrix'],ref['matrix']) and np.array_equal(f,ref['fov'])
            ref_score=ref['pca']
        zones=dict(disc=sg.dt.OD[f]<45,repair=a['repair_mask'][f],vessel=a['vessel_mask'][f])
        zones['rim']=sg.dt.border(f)[f]<12
        store('zones.npy',np.stack(list(zones.values())))
        meta['zone_names']=list(zones)
        base_global=None if r['role']=='fresh' else sg.dt.cached(r,f)
        for k,z in rebuild(a,c,first,KEYS,base_global):
            score,extra=encode(a,c,z,shape)
            if k=='base':
                meta['parity']=float(abs(score-ref_score).max())
                assert meta['parity']<1e-5
                assert np.array_equal(extra,np.load(A/'context'/rid/'guided.npy'))
                original=z['background'][f].copy()
                valid=z['valid'].copy()
            else:
                store(k+'.npy',extra)
                assert np.array_equal(z['valid'],valid)
            store(k+'_pca.npy',score)
            bg=z['background'][f]
            change=abs(bg-original).mean(1)
            meta['quality'][k]=dict(mae=float(abs(bg-c['rgb'][f]).mean()),drift=float(change.mean()),coverage=float(valid[f].mean()),
                **{key+'_drift':float(change[v].mean()) if v.any() else 0 for key,v in zones.items()})
            if r['role']=='round_holdout':store(k+'_green.npy',bg[:,1])
            if k in ('base','both'):store(k+'_rgb.npy',np.uint8(np.clip(np.rint(bg),0,255)))
    save(dest/'stamp.json',meta)
    return meta
def main(n):
    from collections import deque
    freeze()
    rows,bins=partition()
    byid={r['image_id']:r for r in rows}
    pending=fx.old.cohorts()+[byid[rid] for group in bins for rid in group]
    start=time.monotonic()
    todo=deque()
    def check():
        j,r,job=todo.popleft()
        m=job.result()
        if j%20==0 or j in [1,196,197,495]:print('Feedback',j,r['image_id'],round(time.monotonic()-start,1),m.get('parity'),flush=True)
    with ProcessPoolExecutor(n,initializer=init) as pool:
        for i,r in enumerate(pending,1):
            rid=r['image_id']
            needed=[]
            if r['role'] in ('fit','fresh'):needed.append(HERE/'aligned'/rid/'stamp.json')
            if r['role']=='fit':needed.append(HERE/'oof'/rid/'stamp.json')
            while not all(p.exists() for p in needed):
                if todo:check()
                else:
                    if time.monotonic()-start>5000:raise TimeoutError(rid)
                    time.sleep(2)
            todo.append((i,r,pool.submit(calc,r)))
            if len(todo)>=3*n:check()
        while todo:check()
    lock(HERE/'train_features.json',dict(archives={r['image_id']:get(HERE/'training'/r['image_id']/'stamp.json')['files']['guided.npy'] for r in rows},design=sha(HERE/'design.json')))
if __name__=='__main__':main(int(sys.argv[1]))
