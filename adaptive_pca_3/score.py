"""Preserve the original evaluation splits. Calibrate exclusively on normals."""
from generate import *
from calibrate import standardized,bands
from assess import paired,ex,average_precision_score
from collections import defaultdict
import csv
RESULTS=OUT/'results'
ZONES=ARMS
def spatial(noise):
    sums={k:np.zeros(OD.shape,'f') for k in ZONES}
    counts={k:np.zeros(OD.shape,'f') for k in ZONES}
    profiles={k:np.zeros(8) for k in ZONES}
    totals={k:np.zeros(8) for k in ZONES}
    for r in noise:
        a=read(r)
        fov=a['fov']
        b=bands(fov)
        for k in ZONES:
            ok=a['local_ok' if k=='local' else 'valid']
            val=np.minimum(42,a[k])**2
            sums[k][fov]+=val*ok
            counts[k][fov]+=ok
            profiles[k]+=np.bincount(b,weights=val*ok,minlength=8)
            totals[k]+=np.bincount(b,weights=ok.astype(float),minlength=8)
    fitted={}
    for k in ZONES:
        typical=float(sums[k].sum()/counts[k].sum())
        # Shrink towards a field-wide estimate where normal observations are sparse.
        base=np.sqrt((gauss(sums[k],5)+2*typical)/(gauss(counts[k],5)+2))
        edge=np.sqrt((profiles[k]+500*typical)/(totals[k]+500))
        fitted[k+'_base']=base.astype('f')
        fitted[k+'_edge']=edge.astype('f')
    return fitted


def scores(a,noise):
    f=a['fov']
    bins=bands(f)
    return {k:standardized(a[k],k,bins,f,noise) for k in ARMS}

def settings():
    cfg=get(MODEL/'calibration.json')
    assert sha(MODEL/'noise.npz')==cfg['sha'] and sha(OUT/'design.json')==cfg['design']
    with np.load(MODEL/'noise.npz') as z:return cfg['thresholds'],dict(z)

def calibrate():
    ref,cal=split()
    if (MODEL/'calibration.json').exists():return settings()[0]
    noise=spatial(ref)
    xs=defaultdict(list)
    for r in cal:
        for k,v in scores(read(r),noise).items():xs[k].append(v)
    q={k:float(np.quantile(np.concatenate(xs.pop(k)),.995)) for k in ARMS}
    assert min(q.values())>0
    np.savez_compressed(MODEL/'noise.npz',**noise)
    lock(MODEL/'calibration.json',dict(design=sha(OUT/'design.json'),sha=sha(MODEL/'noise.npz'),thresholds=q))
    return q

def init_eval():
    global q,noise,dd,old
    threadpool_limits(1)
    q,noise=settings()
    dd={r['image_id']:r for r in get(DD/'protocol.json')['rows']}
    old={r['id']:r for r in get(RUN/'results/per_photo.json')}

def evaluate(r):
    id=r['image_id']
    a=read(r)
    f=a['fov']
    details=get(RAW/id/'result.json')
    prior=old[id]
    assert prior['role']==r['role']
    base=prior['full']['both']
    maps=scores(a,noise)
    data=read_new(r)
    assert np.array_equal(data['fov'],f) and np.array_equal(a['matrix'],data['matrix'])
    import calibrate as prev
    if not hasattr(evaluate,'previous'):evaluate.previous=prev.load_calibration()
    cutoff,noise0=evaluate.previous
    maps['baseline']=prev.standardized(data['both'],'both',bands(f),f,noise0)
    thresholds=dict(q,baseline=cutoff['both'])
    if id in dd:
        masks,_=ex.truth(dd[id],a['matrix'],f)
        labels={k:m[f] for k,m in masks.items()}
        y=np.logical_or.reduce(list(labels.values()))
        assert y.any() and y.sum()==prior['gt_new']
    else:
        assert r['role']=='round_holdout'
        y=np.zeros(int(f.sum()),bool)
    regions={'field':np.ones(len(y),bool),'disc':OD[f]<=36,'edge':border(f)[f]<12}
    stats={}
    for k,v in maps.items():
        pred=v>thresholds[k]
        hit=int((pred&y).sum())
        m=dict(tp=hit,fp=int(pred.sum()-hit),fn=int(y.sum()-hit))
        for name,zone in regions.items():
            mask=zone&~y
            m[name+'_fpr']=float(pred[mask].mean()) if mask.any() else None
        if y.any():
            m.update(dice=2*hit/int(pred.sum()+y.sum()),precision=hit/max(int(pred.sum()),1),recall=hit/int(y.sum()),
                ap=float(average_precision_score(y,v)),miss=int(hit==0))
            for name,mask in labels.items():
                if mask.any():m[name+'_recall']=float(pred[mask].mean())
        stats[k]=m
    for name in set(base)&set(stats['baseline']):
        assert np.isclose(base[name],stats['baseline'][name],atol=1e-9,rtol=0),(id,name,base[name],stats['baseline'][name])
    return dict(id=id,role=r['role'],gt=int(y.sum()),stats=stats,details=details)
def aggregate(rows):
    result=dict(n=len(rows),stats={},comparisons={})
    for k in ['baseline']+ARMS:
        values=defaultdict(list)
        for r in rows:
            for metric,x in r['stats'][k].items():
                if x!=None:values[metric].append(x)
        agg={name:float(np.mean(xs)) for name,xs in values.items()}
        if 'miss' in values:agg['zero_hits']=sum(values['miss'])
        result['stats'][k]=agg
        if k=='baseline':continue
        diff={}
        for name in ('ap','dice','recall','precision','field_fpr','disc_fpr','edge_fpr'):
            if name not in agg:continue
            x=paired([r['stats'][k][name]-r['stats']['baseline'][name] for r in rows if r['stats'][k][name]!=None])
            x['higher']=x.pop('improved')
            x['lower']=len(rows)-x['higher']-x['ties']
            diff[name]=x
        result['comparisons'][k]=diff
    details=[r['details'] for r in rows]
    result['coverage']={k:float(np.mean([r[k]/r['fov'] for r in details])) for k in ['global_only_support','valid','context_thin']}
    result['missing_pixels']=sum(r['fov']-r['valid'] for r in details)
    result['mean_global_weight']=float(np.mean([r['mean_global_weight'] for r in details]))
    return result
def run_group(pool,role):
    group=[r for r in jobs() if r['role']==role]
    if role!='lesion_dev':assert (MODEL/'selection.json').exists()
    rows=list(pool.map(evaluate,group))
    summary=aggregate(rows)
    print(role,len(rows),flush=True)
    for k,d in summary['stats'].items():
        print(k,{name:round(v,6) for name,v in d.items() if name in ('ap','dice','recall','precision','field_fpr','disc_fpr','zero_hits')})
    lock(RESULTS/(role+'.json'),rows)
    return rows,summary

def main():
    assert get(OUT/'design.json')['code']['score.py']==sha(__file__)
    print('Cutoffs',calibrate(),flush=True)
    summary={}
    with ProcessPoolExecutor(4,initializer=init_eval) as pool:
        dev,summary['lesion_dev']=run_group(pool,'lesion_dev')
        scored=summary['lesion_dev']['stats']
        selected=max(['adaptive','contrast','detail'],key=lambda k:scored[k]['dice'])
        lock(MODEL/'selection.json',dict(method=selected,rule='Top development mean Dice for the protected background',
            dev=sha(RESULTS/'lesion_dev.json'),calibration=sha(MODEL/'calibration.json'),design=sha(OUT/'design.json')))
        print('Selected',selected,flush=True)
        confirm,summary['lesion_confirm']=run_group(pool,'lesion_confirm')
        normals,summary['round_holdout']=run_group(pool,'round_holdout')
    summary['DDR']=aggregate(dev+confirm)
    summary['selected']=selected
    probe={}
    for key in ('baseline','blend','adaptive'):
        group=[r['details']['probe'][key] for r in normals]
        probe[key]={k:float(np.mean([r[k] for r in group])) for k in ('clean_mae','green_mae')}
        probe[key]['copied']={k:float(np.mean([r['copied'][k] for r in group])) for k in group[0]['copied']}
    summary['probe']=probe
    summary['zero_hit_transition']={k:dict(recovered=sum(r['stats']['baseline']['miss'] and not r['stats'][k]['miss'] for r in dev+confirm),
        new_misses=sum(r['stats'][k]['miss'] and not r['stats']['baseline']['miss'] for r in dev+confirm)) for k in ARMS}
    lock(RESULTS/'summary.json',summary)
    flat=[dict(image_id=r['id'],role=r['role'],gt=r['gt'],method=k,**d) for r in dev+confirm+normals for k,d in r['stats'].items()]
    with (RESULTS/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,list(dict.fromkeys(k for r in flat for k in r)))
        writer.writeheader()
        writer.writerows(flat)
    print('Combined',summary['DDR']['stats'][selected],'probe',probe)
if __name__=='__main__':main()
