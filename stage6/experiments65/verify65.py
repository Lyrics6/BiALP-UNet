"""Verify shortlisted masks by direct native pixel counting. Keep all TJDR candidate masks."""
from selection65 import *
from baseline64 import old_mask,native
from final64 import final_masks,inputs
RELEASE=D/'release'
def case_check(r):
    k=r['key']
    src=cached(r)
    choices=selected(maps(r),context(*src),src[2])
    assert np.array_equal(choices['joint'],choices['dots']|choices['area'])
    rows,records=evaluate(r,choices)
    if r['role']=='TJ':base=mask_at(P/'final/cases'/k/'stage64_balanced_ABC.png')
    else:
        old,_=old_mask(r)
        base=old|native(final_masks(**inputs(r))[0]['balanced','ABC'],old.shape)
    gt=np.zeros_like(base)
    if r['ann']:
        for m in labels(r):gt|=m
    for row in rows:
        arm=row['arm']
        if arm=='base':seg=base
        else:seg=base|native(choices[arm],base.shape)
        assert int(seg.sum())==row['tp']+row['fp'] and int(seg[gt].sum())==row['tp'] and not np.any(base&~seg)
        if r['role']=='TJ' and arm!='base':
            path=RELEASE/arm/(k+'.png')
            Image.fromarray(np.uint8(seg)*255).save(path,compress_level=3)
            assert np.array_equal(mask_at(path),seg)
    return rows,records
def audit():
    data=get(D/'patches.json')['rows']
    audit=[]
    for arm in VAR:
        for fold in range(1,6):
            path=D/'models'/(arm+'_'+str(fold))
            done=get(path/'done.json')
            assert sha(path/'net.pt')==done['sha']
            assert get(path/'cfg.json')['source']==sha(D/'fit65.py')
            want=[r for r in data if r['fold']!=fold and (r['role']!='cal' or ('F' in arm and r['weak']))]
            assert set(done['seen'])=={r['key'] for r in want}
            held={r['key'] for r in TEST65 if r['fold']==fold}
            assert len(held)==12 and not held.intersection(done['seen'])
            audit.append(dict(arm=arm,fold=fold,train=len(want),TJ=sum(r['role']=='TJ' for r in want),added=sum(r['role']=='cal' for r in want),holdout=len(held),overlap=0,digest=done['sha']))
    write(RELEASE/'training.csv',audit)
if __name__=='__main__':
    for arm in NAMES[1:]:(RELEASE/arm).mkdir(exist_ok=True,parents=True)
    audit()
    rows=[];rec=[]
    with ThreadPoolExecutor(3) as pool:
        for i,(a,b) in enumerate(pool.map(case_check,TEST65),1):
            rows+=a;rec+=b
            if i%30==0:print(i)
    report(RELEASE,rows,rec)
    folds=[]
    for arm in NAMES:
        for f in range(1,6):
            photos=[r for r in rows if r['fold']==f and r['arm']==arm];assert len(photos)==12
            folds.append(dict(arm=arm,fold=f,n=12,hits=sum(t['touched'] for t in photos),**{k:mean(t[k] for t in photos) for k in ('recall','precision','dice','fp_area')}))
    write(RELEASE/'folds.csv',folds)
    dump(RELEASE/'verified.json',dict(trained=45,rows=len(rows),object_rows=len(rec),native=212*len(NAMES),masks=60*(len(NAMES)-1),baseline=sha(P/'final/summary.csv'),split=sha(H/'split.json')))

