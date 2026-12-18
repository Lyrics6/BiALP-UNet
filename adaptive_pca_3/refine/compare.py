"""Paired four-arm evaluation, keeping calibration, tuning and checks separate."""
from detector import *
from assess import paired,ex,average_precision_score
from collections import defaultdict
import csv
SPEC=get(HERE/'design.json')
ARMS4=SPEC['arms']
SCORES=HERE/'results'
def rows(role):
    return [r for r in jobs() if r['role']==role]

def calibration():
    file=HERE/'thresholds.json'
    if file.exists():
        s=get(file)
        assert s['design']==sha(HERE/'design.json')
        return s
    group=split()[1]
    assert len(group)==32
    xs=defaultdict(list)
    for r in group:
        a=fetch(r)
        for k in ('base','large','dark'):xs[k].append(a[k])
    a={k:np.concatenate(v) for k,v in xs.items()}
    params={};cuts={}
    for i,w in enumerate([0.]+SPEC['large']):
        for j,d in enumerate([0.]+SPEC['dark']):
            tag=str(i)+str(j)
            params[tag]=[w,d]
            cuts[tag]=float(np.quantile(combine(a,w,d),.995))
    assert abs(cuts['00']-1)<1e-5
    cuts['00']=1.
    cfg=dict(cuts=cuts,params=params,design=sha(HERE/'design.json'),calibration=[r['image_id'] for r in group])
    lock(file,cfg)
    return cfg

def init_scoring():
    global cfg,dd,orig,prevq,prevn
    prevq,prevn=settings()
    threadpool_limits(1)
    cfg=get(HERE/'thresholds.json')
    dd={r['image_id']:r for r in get(DD/'protocol.json')['rows']}
    orig={r['id']:r['stats']['detail'] for key in ['lesion_dev','lesion_confirm','round_holdout'] for r in get(OUT/'results'/(key+'.json'))}
def truth(r,a):
    f=a['fov']
    masks,_=ex.truth(dd[r['image_id']],a['matrix'],f)
    union=np.logical_or.reduce(list(masks.values()))
    n,comp,stats,_=cv2.connectedComponentsWithStats(union.astype('uint8'),connectivity=8)
    big=stats[:,cv2.CC_STAT_AREA]>=100
    big[0]=False
    return union[f],dict(large=big[comp][f],**{k:x[f] for k,x in masks.items()})
def basic(y,groups,p):
    tp=int(p[y].sum())
    m=dict(dice=2*tp/int(p.sum()+y.sum()),precision=tp/max(1,int(p.sum())),recall=tp/int(y.sum()),miss=int(tp==0),
           tp=tp,fp=int(p.sum()-tp),fn=int(y.sum()-tp))
    for k,v in groups.items():
        if v.any():m[k+'_recall']=float(p[v].mean())
    return m
def tune(r):
    a=fetch(r)
    y,g=truth(r,a)
    record={}
    for tag,params in cfg['params'].items():
        if '0' not in tag:continue
        p=combine(a,*params)>cfg['cuts'][tag]
        record[tag]=basic(y,g,p)
    return record
def summarize(ms):
    out=defaultdict(list)
    for m in ms:
        for k,x in m.items():out[k].append(x)
    means={k:float(np.mean(x)) for k,x in out.items()}
    if 'miss' in out:means['zero_hits']=int(sum(out['miss']))
    return means
def select(pool):
    dev=list(pool.map(tune,rows('lesion_dev')))
    assert len(dev)==80
    stats={key:summarize([r[key] for r in dev]) for key in dev[0]}
    lv=lambda k:(stats[k]['dice']+stats[k]['large_recall'])/2
    dv=lambda k:(stats[k]['dice']+.5*(stats[k]['MA_recall']+stats[k]['HE_recall']))/2
    large=max([k for k in stats if k[0]!='0'],key=lv)
    dark=max([k for k in stats if k[1]!='0'],key=dv)
    ids=dict(base='00',large=large,dark=dark,both=large[0]+dark[1])
    spec=get(HERE/'thresholds.json')
    methods={name:dict(weights=spec['params'][id],cut=spec['cuts'][id]) for name,id in ids.items()}
    saved=HERE/'selection.json'
    original=get(saved)['score_code'] if saved.exists() else sha(__file__)
    lock(saved,dict(methods=methods,development=stats,thresholds=sha(HERE/'thresholds.json'),
        protocol=sha(HERE/'design.json'),score_code=original))
    lock(HERE/'evaluation.json',dict(selection=sha(saved),scorer=sha(__file__),
        ap='Use original standardized baseline before division, avoiding float32 ties. Identical decision masks verified.'))
    print('Selected',methods,flush=True)
def evaluate(r):
    id=r['image_id']
    a=fetch(r)
    f=a['fov']
    normal=r['role']=='round_holdout'
    y,regions=(np.zeros(int(f.sum()),bool),{}) if normal else truth(r,a)
    rec=dict(id=id,role=r['role'],gt=int(y.sum()),sizes={k:int(v.sum()) for k,v in regions.items()},main={},fixed={})
    archived=standardized(read(r)['detail'],'detail',bands(f),f,prevn)
    assert np.array_equal(archived/prevq['detail'],a['base'])
    assert np.array_equal(archived>prevq['detail'],a['base']>1)
    disc=OD[f]<=36
    for branch,spec in get(HERE/'selection.json')['methods'].items():
        val=combine(a,*spec['weights'])
        for key,cut in [('main',spec['cut']),('fixed',1.)]:
            pred=val>cut
            m={} if normal else basic(y,regions,pred)
            m.update(field_fpr=float(pred[~y].mean()),disc_fpr=float(pred[disc&~y].mean()))
            if key=='main' and not normal:
                # Preserve the original float32 tie ordering before division by the cutoff.
                m['ap']=float(average_precision_score(y,archived if branch=='base' else val))
            rec[key][branch]=m
        if branch=='base':
            prev=orig[id]
            for field in set(prev)&set(rec['main']['base']):
                assert abs(prev[field]-rec['main']['base'][field])<1e-8,(id,field)
    return rec

def aggregate(group,method):
    out=dict(n=len(group),stats={},changes={},counts={})
    for branch in ARMS4:
        out['stats'][branch]=summarize([r[method][branch] for r in group])
        if branch=='base':continue
        changes={}
        for metric in ('dice','recall','precision','ap','large_recall','MA_recall','HE_recall','field_fpr','disc_fpr'):
            diffs=[r[method][branch][metric]-r[method]['base'][metric] for r in group if metric in r[method][branch]]
            if not diffs:continue
            m=paired(diffs)
            m['higher']=m.pop('improved')
            m['lower']=len(diffs)-m['higher']-m['ties']
            out['counts'][metric]=len(diffs)
            changes[metric]=m
        if 'dice' in changes:
            changes['zero_recovered']=[r['id'] for r in group if r[method]['base']['miss'] and not r[method][branch]['miss']]
            changes['zero_new']=[r['id'] for r in group if not r[method]['base']['miss'] and r[method][branch]['miss']]
        out['changes'][branch]=changes
    for k in ['dark','large']:
        metric='dice' if 'dice' in out['stats'][k] else 'field_fpr'
        out['both_minus_'+k]=paired([r[method]['both'][metric]-r[method][k][metric] for r in group])
    return out
def main():
    threadpool_limits(1)
    assert SPEC['code']==sha(HERE/'detector.py')
    calibration()
    with ProcessPoolExecutor(4,initializer=init_scoring) as pool:
        select(pool)
        results=[]
        for role in ['lesion_dev','lesion_confirm','round_holdout']:
            tests=rows(role)
            deadline=time.monotonic()+300
            while not all((HERE/'cache'/r['image_id']/'stamp.json').exists() for r in tests):
                if time.monotonic()>deadline:raise RuntimeError('Prediction cache incomplete')
                time.sleep(2)
            results.extend(pool.map(evaluate,tests))
            print('Scored',role,flush=True)
    summary={}
    for key in ['main','fixed']:
        summary[key]={}
        for role in ['lesion_dev','lesion_confirm','DDR','round_holdout']:
            subset=[r for r in results if r['role']==role or role=='DDR' and r['role'].startswith('lesion')]
            group=aggregate(subset,key)
            summary[key][role]=group
            print(key,role)
            for k,v in group['stats'].items():
                print(k,{t:round(x,6) for t,x in v.items() if t in ['dice','MA_recall','HE_recall','large_recall','field_fpr','zero_hits','precision','recall']})
    probes=[get(HERE/'cache'/r['image_id']/'stamp.json')['probe'] for r in rows('round_holdout')]
    summary['probe']={}
    for k in ('base','large'):
        summary['probe'][k]=dict(clean_mae=float(np.mean([v[k]['clean_mae'] for v in probes])),
            copied=summarize([v[k]['copied'] for v in probes]))
    print('Controlled spots',summary['probe'])
    lock(SCORES/'per_photo.json',results)
    lock(SCORES/'summary.json',summary)
    flat=[dict(id=r['id'],role=r['role'],gt=r['gt'],method=key,branch=k,**m) for r in results for key in ['main','fixed'] for k,m in r[key].items()]
    with (SCORES/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for v in flat for k in v)))
        w.writeheader()
        w.writerows(flat)
if __name__=='__main__':main()
