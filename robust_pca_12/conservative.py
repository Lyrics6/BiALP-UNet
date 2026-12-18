"""Exploratory safeguard after the first analysis. No changes to the four locked arms."""
from calibrate import *
def background_level(ratios,fov):
    interior=(border(fov)[fov]>12)&(OD[fov]>48)
    # An elevated bulk of scores can indicate a noisy image. Limit the adjustment.
    return float(np.quantile(ratios['both'][interior],.75)) if interior.sum()>200 else 0.
def combined(ratios,field,normal):
    scale=float(np.clip(background_level(ratios,field)/normal,1.,1.3))
    # Require continuous support from both an absolute and a locally standardized residual.
    # Never remove the complete, separate candidate and disagreement maps.
    score=np.power(ratios['both'],.65)*np.power(ratios['quality'],.35)/scale
    return score,scale
def ratios_from(a,q,n):
    return {k:x/q[k] for k,x in scores(a,n).items()}
def fit():
    q,n=load_calibration()
    files=split()[1]
    levels=[]
    for r in files:
        a=read_raw(r)
        levels.append(background_level(ratios_from(a,q,n),a['fov']))
    reference=float(np.median(levels))
    cfg=dict(code=sha(Path(__file__)),calibration=sha(ROOT/'calibration.json'),normal=reference,
        purpose='Exploratory second look only. Fixed cutoff 1. Do not choose over the original by confirmation performance.')
    lock(ROOT/'conservative.json',cfg)
    return reference
def init2():
    import experiment as ex
    global q,n,model,ref,dd
    threadpool_limits(limits=1)
    model=Background()
    q,n=load_calibration()
    ref=get(ROOT/'conservative.json')['normal']
    dd={r['image_id']:r for r in get(DD/'protocol.json')['rows']}
def score(r):
    import experiment as ex
    from stress import TYPES,perturb
    from sklearn.metrics import average_precision_score
    m=read_raw(r)
    f=m['fov']
    ratios=ratios_from(m,q,n)
    safe,scale=combined(ratios,f,ref)
    valid=safe>1
    od=OD[f]<=36
    record=dict(id=r['image_id'],role=r['role'],scale=scale)
    if r['role']=='round_holdout':
        record.update(field_fpr=float(valid.mean()),disc_fpr=float(valid[od].mean()))
        a=load_stage(r)
        v=get(ROOT/'views'/(r['sha256']+'.json'))
        check={}
        for t in TYPES:
            b,T=perturb(a,v,t,1 if int(r['sha256'],16)%2==0 else -1)
            inv=np.linalg.inv(T)
            new=model.predict(b,v)
            g=b['fov']
            rr=ratios_from(dict(fov=g,**{k:x[g] for k,x in new['raw'].items()}),q,n)
            y,_=combined(rr,g,ref)
            overlap=(border(f)>10)&(warp(border(g),inv)>10)&full(m['valid']&m['valid_new'],f)&(warp((new['valid']&new['valid_new']).astype('f'),inv)>.99)
            x=full(safe,f)[overlap]
            y=warp(full(y,g),inv)[overlap]
            check[t]=float(((x>1)!=(y>1)).mean())
        record.update(flips=check)
    else:
        truth=ex.truth(dd[r['image_id']],m['matrix'],f)[0]
        y=np.logical_or.reduce(list(truth.values()))[f]
        tp=int((valid&y).sum())
        review=od&((ratios['pilot']>1)|(ratios['quality']>1)|(ratios['both']>1))&~valid
        record.update(ap=float(average_precision_score(y,safe)),dice=float(2*tp/(valid.sum()+y.sum())),
            precision=float(tp/max(valid.sum(),1)),recall=float(tp/y.sum()),disc_hit=int((y&od&valid).sum()),
            review_hit=int((review&y).sum()),review_total=int(review.sum()))
    return record
if __name__=='__main__':
    fit()
    tests=[r for r in jobs() if r['role']!='normal_calibration']
    with ProcessPoolExecutor(4,initializer=init2) as pool:rows=list(pool.map(score,tests))
    summary={}
    for role in ('round_holdout','lesion_dev','lesion_confirm'):
        subset=[r for r in rows if r['role']==role]
        summary[role]={k:float(np.mean([r[k] for r in subset])) for k in subset[0] if k not in ('id','role','flips')}
        if role=='round_holdout':
            summary[role]['flips']={k:float(np.mean([r['flips'][k] for r in subset])) for k in subset[0]['flips']}
        print(role,summary[role],flush=True)
    save(ROOT/'results'/'conservative.json',dict(summary=summary,rows=rows))
