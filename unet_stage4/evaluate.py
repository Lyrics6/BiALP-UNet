"""Choose on the previous 80 images only. Read new validation truth after locking selection."""
from infer import *
import csv
from assess import paired,ex,average_precision_score
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

RESULT=H/'results'
def inputs(r):
    dest=CACHE/r['image_id']
    with np.load(dest/'reference.npz') as z:a=dict(z)
    for key in NAME:
        stamp=get(dest/(key+'.json'))
        assert stamp['identity']==dict(source=r['sha256'],model=sha(H/'models'/key/'complete.json'),design=sha(H/'design.json'))
        assert stamp['score']==sha(dest/(key+'.npy')) and stamp['reference']==sha(dest/'reference.npz')
        a[key]=np.load(dest/(key+'.npy'))
    return a
def init():
    global dd
    bridge.threadpool_limits(1)
    dd={r['image_id']:r for r in get(DD/'protocol.json')['rows']}
def truth(r,a):
    f=a['fov']
    if r['role']=='round_holdout':return np.zeros(f.sum(),bool),{}
    item=r if r['role']=='fresh' else dd[r['image_id']]
    masks,_=ex.truth(item,a['matrix'],f)
    return np.logical_or.reduce(list(masks.values()))[f],{k:x[f] for k,x in masks.items()}
def curve(v,y):
    counts=np.searchsorted(np.array(QGRID,'f'),v,side='left')
    def above(x):return np.cumsum(np.bincount(x,minlength=len(QGRID)+1)[::-1])[::-1][1:]
    return 2*above(counts[y])/(above(counts)+y.sum())
def dev(r):
    assert r['role']=='lesion_dev'
    a=inputs(r)
    y,_=truth(r,a)
    assert y.any()
    return np.stack([curve(v,y) for v in [a['fit80'],a['fit_all']]+[fusion(a['fit_all'],a['pca'],w) for w in MIX]])
def select(pool,items):
    subset=[r for r in items if r['role']=='lesion_dev']
    assert len(subset)==80
    means=np.mean(list(pool.map(dev,subset)),0)
    thresholds=np.argmax(means,axis=1)
    selected=int(np.argmax(means.max(1)[2:]))+2
    cfg=dict(design=sha(H/'design.json'),protocol=sha(H/'protocol.json'),models={k:sha(H/'models'/k/'net.pt') for k in NAME},
       cutoffs=dict(pca=1.,fit80=QGRID[thresholds[0]],fit_all=QGRID[thresholds[1]],fusion=QGRID[thresholds[selected]]),
       weight=MIX[selected-2],dev=[r['image_id'] for r in subset],scores=means.tolist())
    lock(H/'selection.json',cfg)
    print('Selected',cfg['cutoffs'],cfg['weight'],means.max(1),flush=True)
def evaluate(r):
    cfg=get(H/'selection.json')
    a=inputs(r)
    y,labels=truth(r,a)
    f=a['fov']
    vals={k:a[k] for k in ['pca',*NAME]}
    vals['fusion']=fusion(a['fit_all'],a['pca'],cfg['weight'])
    record=dict(id=r['image_id'],role=r['role'],annotated=int(y.sum()),pixels=len(y),stats={})
    for k,v in vals.items():
        pred=v>cfg['cutoffs'][k]
        hit=int(pred[y].sum())
        m=dict(field_fpr=float(pred[~y].mean()),tp=hit,fp=int(pred.sum())-hit,fn=int(y.sum())-hit)
        if y.any():
            m.update(dice=2*hit/int(pred.sum()+y.sum()),recall=hit/int(y.sum()),precision=hit/max(1,int(pred.sum())),
                ap=float(average_precision_score(y,v)),zero_hit=int(hit==0))
            for name,x in labels.items():
                if x.any():m[name+'_recall']=float(pred[x].mean())
        record['stats'][k]=m
    return record
def aggregate(group):
    stats={}
    for key in group[0]['stats']:
        b=defaultdict(list)
        for r in group:
            for metric,v in r['stats'][key].items():b[metric].append(v)
        stats[key]={metric:float(np.mean(v)) for metric,v in b.items()}
        if b.get('zero_hit'):stats[key]['misses']=sum(b['zero_hit'])
    comparisons={}
    for target,base in [('fit80','pca'),('fit_all','pca'),('fit_all','fit80'),('fusion','fit_all'),('fusion','pca')]:
        diff={}
        for metric in ['dice','recall','precision','field_fpr','ap','MA_recall','HE_recall']:
            values=[r['stats'][target][metric]-r['stats'][base][metric] for r in group if metric in r['stats'][target]]
            if values:
                z=paired(values)
                z['higher']=z.pop('improved')
                z['lower']=len(values)-z['higher']-z['ties']
                diff[metric]=z
        comparisons[target+'-'+base]=diff
    return dict(n=len(group),positive=sum(r['annotated']>0 for r in group),stats=stats,comparisons=comparisons)
def main():
    trial_design()
    tests=cohorts()
    train=get(H/'fit_all.json')['rows']
    assert not {r['sha256'] for r in train}&{r['sha256'] for r in tests}
    assert len({r['sha256'] for r in tests})==len(tests)
    assert get(H/'fit80.json')['rows']==train[:80]
    with ProcessPoolExecutor(4,initializer=init) as pool:
        select(pool,tests)
        rows=[]
        for i,r in enumerate(pool.map(evaluate,tests),1):
            rows.append(r)
            if i%40==0:print('Scored',i,flush=True)
    lock(RESULT/'per_photo.json',rows)
    summary={}
    for role in ['lesion_dev','lesion_confirm','previous120','fresh','round_holdout']:
        subset=[r for r in rows if r['role']==role or (role=='previous120' and r['role'].startswith('lesion'))]
        summary[role]=aggregate(subset)
        print(role,len(subset),summary[role]['positive'])
        for key,m in summary[role]['stats'].items():
            print(key,{k:round(v,6) for k,v in m.items() if k in ('dice','precision','recall','ap','misses','field_fpr','MA_recall','HE_recall')})
    lock(RESULT/'summary.json',summary)
    flat=[dict(image_id=r['id'],role=r['role'],gt=r['annotated'],method=k,**v) for r in rows for k,v in r['stats'].items()]
    with (RESULT/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(x for r in flat for x in r)))
        w.writeheader()
        w.writerows(flat)
if __name__=='__main__':main()
