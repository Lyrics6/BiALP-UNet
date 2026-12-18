"""Supplementary study. Reuse the frozen scoring functions with separate data sources."""
from verify53 import *
from types import FunctionType
def bind53(fn,**sources):
    # Local bindings leave the signed primary study scripts and their globals intact.
    return FunctionType(fn.__code__,dict(fn.__globals__,**sources),fn.__name__,fn.__defaults__)
def readv53(r,g):
    a,t,y,labels,f,base=read53(r,g)
    d=C53/r['image_id']
    meta=get(d/'verified.json')
    assert meta['model']==sha(V53/'done.json') and meta['data']==sha(d/'details.json')
    assert meta[g]==sha(d/(g+'_check.npy'))
    with np.load(d/(g+'_detail.npz')) as z:idx=z['idx']
    score=np.load(d/(g+'_check.npy'))
    assert len(idx)==len(score) and not base.ravel()[idx].any() and f.ravel()[idx].all()
    return a,dict(idx=idx,score=score,base=t['base']),y,labels,f,base
def verify_scores(t):return [('V',t['score'])]
def trial53():
    fx.prior.init()
    first=check53()
    policy=get(D53/'design.json')
    rows=ordered45()[:80]
    curve=bind53(curve53,read53=readv53,responses53=verify_scores)
    with ThreadPoolExecutor(3) as p:curves,small,counts=zip(*p.map(curve,rows))
    means=np.mean(curves,0)[:,0]
    dice=means[:,0].mean(0)
    rates=means[:,1].max(0)
    tiny=np.sum(small,0)[0]
    assert sum(counts)==first['tiny_ex'] and tiny[-1]==first['base_covered25'] and abs(dice[-1]-first['base_dice'])<1e-9
    cfg=dict(dev=first['dev'],code=sha(__file__),verifier=sha(V53/'done.json'),cuts={},performance={},primary='base')
    for mode in MODES53:
        if mode=='dice':pos=len(dice)-1-int(np.argmax(dice[::-1]))
        else:pos=int(np.flatnonzero(rates<=policy['budget' if mode=='standard' else 'strict'])[0])
        cfg['cuts'][mode]={'V':int(CUTS53[pos])}
        cfg['performance'][mode]=dict(mean_dice=float(dice[pos]),extra_fpr=float(rates[pos]),covered25=int(tiny[pos]),
             aligned_dice=float(means[0,0,pos]),native_dice=float(means[1,0,pos]))
        if mode=='standard' and dice[pos]>dice[-1] and tiny[pos]>tiny[-1]:cfg['primary']='V'
    print(cfg['cuts'],cfg['performance'],cfg['primary'])
    lock(R53/'verifier_selection.json',cfg)
    ref={r['id']:r for r in get(R52/'all_photos.json')}
    old={(r['id'],r['kind'],r['index']):r for r in get(R52/'all_lesions.json')}
    assess=bind53(assess53,read53=readv53,responses53=verify_scores)
    items=get(R53/'photos.json')
    lesions=get(R53/'lesions.json')
    extra=[];details=[]
    with ThreadPoolExecutor(3) as pool:
        for row,(rec,ll) in zip(items,pool.map(lambda r:assess(r,cfg,ref,old),cases51()),strict=True):
            assert rec['id']==row['id']
            extra.extend(ll)
            for g in GRIDS:
                for mode in MODES53:
                    q=row[g][mode]
                    assert q['base']==rec[g][mode]['base']
                    q['V']=rec[g][mode]['V']
                    details.append(dict(id=row['id'],role=row['role'],grid=g,mode=mode,**q['V']))
    for row,rec in zip(lesions,extra,strict=True):
        assert all(row[k]==v for k,v in rec.items() if k in row)
        row.update(rec)
    write53('verifier_photos.csv',details)
    write53('verifier_lesions.csv',extra)
    save(R53/'combined_lesions.json',lesions)
    save(R53/'combined_photos.json',items)
    combined=bind53(summarize53,ALL53=ALL53+['V'],ARMS53=ARMS53+['V'])(items,lesions)
    save(R53/'combined.json',combined)
    print('done')
if __name__=='__main__':trial53()
