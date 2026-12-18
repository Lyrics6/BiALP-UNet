"""Exploratory policies fixed after seeing the 60 TJDR and 16-normal panel."""
from fusion63 import *
def proposals(e,box,base,field,s,cuts):
    def area(m):
        h,w=base.shape
        iy=mapping(h,m.shape[0]);ix=mapping(w,m.shape[1])
        y,x=np.where(base)
        return int(np.bincount(iy)@m.astype('i8')@np.bincount(ix)-m[iy[y],ix[x]].sum())
    strong=adapt(e,'strong')
    normal=addition(e,s,cuts,box,True)
    wide=addition(e,s,cuts,box,True,'open')
    pred=int(base.sum())
    # Large expansion in sparse images can originate from shading, so limit it.
    def route(candidate,floor,cap):
        if pred<floor*field or area(candidate)>cap*pred+.002*field:return strong
        return candidate
    return dict(base=np.zeros_like(strong),strong=strong,ABCD=normal,ABCD_open=wide,
                controlled=route(normal,.005,2),recall=route(wide,.005,2),
                cautious=route(normal,.01,1.5),guard=route(wide,.01,1.5))
def primary(r,base,field):
    box=get(CACHE/(r['key']+'.json'))['box']
    return proposals(evidence(old_values(r),box),box,base,int(field.sum()),*new_values(r,'BCD'))
if __name__=='__main__':
    import evaluate63 as ev
    ev.variants=lambda r,partial,base,field:primary(r,base,field)
    (OUT/'policy').mkdir(exist_ok=True)
    records=[r for r in sources() if r['role']!='cal']
    rows=[];parts=[]
    def run(r):
        data,blocks=ev.measure(r)
        old,field,gt,_=reference(r)
        k=r['key']
        base=mask_at(H/'masks/recall'/(k+'.png'))
        masks=primary(r,base,field)
        for row in data:
            name=row['arm']
            if name not in ['controlled','recall','guard','ABCD']:continue
            p=base|native(masks[name],base.shape)
            assert not (base&~p).any() and p.sum()==row['tp']+row['fp'] and p[gt].sum()==row['tp']
            if r['role']=='TJ':
                dest=OUT/'policy'/name
                dest.mkdir(exist_ok=True)
                Image.fromarray(np.uint8(p)*255).save(dest/(k+'.png'),compress_level=3)
        return data,blocks
    with ThreadPoolExecutor(3) as pool:
        for j,(rr,bb) in enumerate(pool.map(run,records)):
            rows.extend(rr);parts.extend(bb)
            if j%20==19:print(j+1)
    write(OUT/'policy/photos.csv',rows);write(OUT/'policy/blocks.csv',parts)
    result=ev.summary(rows,parts)
    write(OUT/'policy/summary.csv',result)
    for r in result:print(r['arm'],r['all_hits'],r['weak_hits'],r['miss_25'],*[round(r[k]*100,3) for k in ['recall','precision','dice','ddr_precision','normal_fp_area']])

