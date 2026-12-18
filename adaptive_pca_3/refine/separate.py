"""Exploratory experiment after the four-arm comparison. Preserve bright candidates."""
from compare import *
import compare
from run_image import configuration
EXTRA=HERE/'separate'
BUDGETS=[.00025,.0005,.001,.0015,.002,.003]
def dark_score(a):
    # Require angular compactness, local depression and pre-existing PCA evidence.
    return np.sqrt(np.minimum(1.3,a['dark'])*np.minimum(a['base'],1.))
def ratios(a,methods,threshold):
    base=a['base']
    big=combine(a,*methods['large']['weights'])/methods['large']['cut']
    evidence=dark_score(a)/threshold
    return dict(base=base,large=big,dark=np.maximum(base,evidence),both=np.maximum(big,evidence))
def calibrate_extra():
    vals=[]
    for r in split()[1]:
        a=fetch(r)
        vals.append(np.where(a['base']>1,0,dark_score(a)))
    return np.quantile(np.concatenate(vals),1-np.array(BUDGETS)).tolist()
def initialize():
    global methods,cuts
    compare.init_scoring()
    methods=configuration()
    cuts=get(EXTRA/'design.json')['thresholds']
def trial(r):
    a=fetch(r)
    y,regions=truth(r,a)
    v=dark_score(a)
    base=a['base']>1
    return [basic(y,regions,base|(v>t)) for t in cuts]
def score_one(r):
    a=fetch(r)
    f=a['fov']
    sel=get(EXTRA/'selection.json')
    norm=r['role']=='round_holdout'
    y,g=(np.zeros(f.sum(),bool),{}) if norm else truth(r,a)
    out={}
    disc=(OD[f]<=36)&~y
    for k,v in ratios(a,methods,sel['cut']).items():
        p=v>1
        m={} if norm else basic(y,g,p)
        m.update(field_fpr=float(p[~y].mean()),disc_fpr=float(p[disc].mean()))
        if not norm:m['ap']=float(average_precision_score(y,v))
        out[k]=m
    return dict(id=r['image_id'],role=r['role'],main=out)
def main():
    threadpool_limits(1)
    lock(EXTRA/'design.json',dict(previous=sha(SCORES/'summary.json'),code=sha(__file__),budgets=BUDGETS,
        thresholds=calibrate_extra(),selection='highest 80-photo dev Dice for adding compact dark candidates to baseline; reuse threshold without change for both'))
    with ProcessPoolExecutor(4,initializer=initialize) as pool:
        trials=list(pool.map(trial,rows('lesion_dev')))
        dev=[summarize(group) for group in zip(*trials)]
        for b,m in zip(BUDGETS,dev):print(b,m['dice'],m['MA_recall'],m['HE_recall'],m['zero_hits'])
        idx=int(np.argmax([s['dice'] for s in dev]))
        lock(EXTRA/'selection.json',dict(cut=get(EXTRA/'design.json')['thresholds'][idx],
             budget=BUDGETS[idx],design=sha(EXTRA/'design.json'),development=dev))
        print('Selected',BUDGETS[idx],flush=True)
        records=list(pool.map(score_one,[r for r in jobs() if r['role']!='normal_calibration']))
    summary={}
    for role in ['lesion_dev','lesion_confirm','DDR','round_holdout']:
        group=[r for r in records if r['role']==role or role=='DDR' and r['role'].startswith('lesion')]
        summary[role]=aggregate(group,'main')
        print(role)
        for k,d in summary[role]['stats'].items():
            print(k,{t:round(v,6) for t,v in d.items() if t in ['dice','large_recall','MA_recall','HE_recall','zero_hits','field_fpr','recall','precision']})
    lock(EXTRA/'per_photo.json',records)
    lock(EXTRA/'summary.json',summary)
    flat=[dict(id=r['id'],role=r['role'],arm=k,**m) for r in records for k,m in r['main'].items()]
    with (EXTRA/'per_photo.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,list(dict.fromkeys(k for row in flat for k in row)))
        writer.writeheader()
        writer.writerows(flat)
if __name__=='__main__':main()
