"""Evaluate only after locking all development decisions. Retain the original connected components."""
from select53 import *
def check53():
    protocol53()
    cfg=get(R53/'selection.json')
    assert cfg['design']==sha(D53/'design.json') and cfg['model']==sha(M53/'net.pt') and cfg['code']==sha(D53/'select53.py')
    return cfg
def assess53(r,cfg,ref,old):
    rid=r['image_id']
    start=time.monotonic()
    while not (C53/rid/'ready.json').exists():
        if time.monotonic()-start>1000:raise TimeoutError(rid)
        time.sleep(3)
    item=dict(id=rid,role=r['role'])
    lesions=[]
    for g in GRIDS:
        a,t,y,labels,f,base=read53(r,g)
        reference=ref[rid][g]['balanced']
        gt=int(y.sum())
        area=len(t['base'])
        idx=t['idx']
        neg=int(f.sum())-gt
        tp=int(y.ravel()[t['base']].sum())
        byclass={k:(int(base[m].sum()),int((f&m).sum())) for k,m in labels.items()}
        if g=='native':
            indices=[]
            for k,m in labels.items():
                for j,n,h,diam,pts in objects53(m,f,t):
                    prior=old[rid,k,j]
                    assert h==prior['balanced'] and n==prior['size']
                    lesions.append(dict(id=rid,role=r['role'],kind=k,index=j,size=n,scale=prior['scale'],diameter=diam,base=h))
                    indices.append(pts)
        else:
            disc=fb.sg.dt.OD<45
            discfp=int((base&disc&~y).sum())
        def measure(extra):
            total=area+len(extra)
            gain=int(y.ravel()[extra].sum())
            hit=tp+gain
            stat=dict(tp=hit,fp=total-hit,fn=gt-hit,field_fpr=(total-hit)/neg,new_tp=gain,new_fp=len(extra)-gain)
            if gt:
                stat.update(dice=2*hit/(gt+total),recall=hit/gt,precision=hit/max(1,total),zero_hit=int(hit==0))
                for k,(b,count) in byclass.items():
                    if count:stat[k+'_recall']=(b+int(labels[k].ravel()[extra].sum()))/count
            if g=='aligned':
                stat['disc_fp']=discfp+int((disc.ravel()[extra]&~y.ravel()[extra]).sum())
            if not gt and g=='native':
                whole=base.copy()
                whole.ravel()[extra]=1
                stat['components']=components45(whole)
            return stat
        orig=measure(np.array([],dtype='i'))
        for k in orig.keys()&reference.keys()-{'new_tp','new_fp'}:assert orig[k]==reference[k],(rid,k,orig[k],reference[k])
        out=item[g]={m:dict(base=orig) for m in MODES53}
        for k,z in responses53(t):
            cache={}
            for mode in MODES53:
                cut=cfg['cuts'][mode][k]
                if cut not in cache:
                    extra=idx[z>cut]
                    stat=measure(extra)
                    counts=[int((z[pts]>cut).sum()) for pts in indices] if g=='native' else []
                    cache[cut]=(stat,counts)
                out[mode][k],counts=cache[cut]
                if g=='native':
                    for record,plus in zip(lesions,counts,strict=True):record[mode+'_'+k]=record['base']+plus
    return item,lesions
def write53(file,data):
    with (R53/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        w.writeheader();w.writerows(data)
def run53():
    fx.prior.init()
    cfg=check53()
    ref={r['id']:r for r in get(R52/'all_photos.json')}
    old={(r['id'],r['kind'],r['index']):r for r in get(R52/'all_lesions.json')}
    rows=[];lesions=[]
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,(rec,objs) in enumerate(pool.map(lambda r:assess53(r,cfg,ref,old),cases51()),1):
            rows.append(rec);lesions.extend(objs)
            if i==1 or i%20==0:print(i,len(lesions),round(time.monotonic()-start,1))
    assert len(lesions)==len(old)==3410
    save(R53/'photos.json',rows)
    save(R53/'lesions.json',lesions)
    write53('lesions.csv',lesions)
    write53('photos.csv',[dict(id=r['id'],role=r['role'],grid=g,mode=m,arm=k,**z) for r in rows for g in GRIDS for m in MODES53 for k,z in r[g][m].items()])
    print('done',len(rows))
if __name__=='__main__':run53()
