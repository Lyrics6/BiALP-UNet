from measure65 import *
from blend65 import *
def case(r):
    k=r['key']
    limit=time.monotonic()+720
    while not (MAPS/k/'HIDEF0.npy').exists():
        if time.monotonic()>limit:raise TimeoutError(k)
        time.sleep(1)
    v=maps(r)
    cx=context(*cached(r))
    choices=options(v,cx)
    if r['role']!='TJ':choices.update(ablate(v,cx,False))
    return evaluate(r,choices)
if __name__=='__main__':
    rows=[];rec=[]
    with ThreadPoolExecutor(2) as pool:
        for i,(a,b) in enumerate(pool.map(case,TEST65),1):
            rows+=a;rec+=b
            if i%20==0:print(i)
            if i==60:report(D/'development',rows,rec)
    # Combine the locked-budget single-method dev and review tables for shared arms.
    single=table(D/'ablation/photos.csv')
    ids={v['arm'] for v in rows if v['group']=='normal'}
    for r in single:
        if r['arm'] in ids and r['arm']!='base':
            for k in ['fold','tp','fp','gt','field','added_tp','added_fp','touched']:r[k]=int(r[k])
            for k in ['recall','precision','dice','fp_area']:r[k]=float(r[k])
            rows.append(r)
    for r in table(D/'ablation/objects.csv'):
        if r['arm'] in ids and r['arm']!='base':
            for k in ['fold','index','area','before','large','weak','x','y','w','h','hit']:r[k]=int(r[k])
            for k in ['diameter','coverage']:r[k]=float(r[k])
            rec.append(r)
    report(D/'comparison',rows,rec)

