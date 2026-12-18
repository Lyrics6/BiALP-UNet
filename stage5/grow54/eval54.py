"""Score aligned masks and original annotations. Ground truth never enters grow54."""
from seed54 import *
def check54():
    cfg=selected54()
    q=get(RES54/'seed_choice.json')
    assert q['code']==sha(D54/'seed54.py') and q['first']==sha(RES54/'selection.json')
    return cfg,q['primary']
def outline54(x):
    return x-cv2.erode(x,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
def boundary54(rim,near,mask):
    p=outline54(mask)
    nearp=cv2.dilate(p,np.ones((3,3),np.uint8))
    u=cv2.countNonZero(p&near)/max(1,cv2.countNonZero(p))
    v=cv2.countNonZero(rim&nearp)/max(1,cv2.countNonZero(rim))
    return 2*u*v/max(1e-12,u+v)
def baseline54(k):
    return 'C' if k in ['C','C_seed'] else 'BC' if k in ['BC','BC_seed'] else 'AC'
def assess54(r,cfg,ref,old):
    rid=r['image_id']
    rec=dict(id=rid,role=r['role'])
    objs=[]
    for g in GRIDS:
        a=field44(rid)
        y,labels,f=truth52(r,a,g)
        idx,masks=extended54(r,g,f.shape,cfg)
        gt=int(y.sum());den=int(f.sum())-gt
        target=y.ravel()[idx]
        bytype={k:(m.ravel()[idx],int((m&f).sum())) for k,m in labels.items()}
        if g=='aligned' and gt:
            rim=outline54(np.uint8(y))
            near=cv2.dilate(rim,np.ones((3,3),np.uint8))
        if g=='native':
            for k,m in labels.items():
                n,lab,st,_=cv2.connectedComponentsWithStats(np.uint8(m))
                size=np.bincount(lab[m&f],minlength=n)
                index=lab.ravel()[idx]
                counts={name:np.bincount(index[use],minlength=n) for name,use in masks.items()}
                for j in np.flatnonzero(size):
                    prior=old[rid,k,j]
                    assert size[j]==prior['size']
                    obj=dict(id=rid,role=r['role'],kind=k,index=int(j),scale=prior['scale'],size=int(size[j]))
                    for name,c in counts.items():
                        obj[name]=int(c[j])
                        if name in HIGH:assert obj[name]==prior['standard_'+name]
                        assert obj[name]>=int(counts[baseline54(name)][j])
                    objs.append(obj)
                del lab
        stats=rec[g]={}
        if not gt and g=='native':graph=Lattice(idx,f.shape)
        for k,pred in masks.items():
            base=masks[baseline54(k)]
            assert not (base&~pred).any()
            extra=pred&~base
            n=int(pred.sum());tp=int((pred&target).sum())
            gains=int((target&extra).sum())
            item=stats[k]=dict(tp=tp,fp=n-tp,fn=gt-tp,field_fpr=(n-tp)/den,new_tp=gains,new_fp=int(extra.sum())-gains)
            if gt:
                item.update(dice=2*tp/(gt+n),precision=tp/max(1,n),recall=tp/gt)
                for kind,(m,total) in bytype.items():
                    if total:item[kind+'_recall']=int((pred&m).sum())/total
                if g=='aligned':
                    mask=np.zeros(f.shape,np.uint8);mask.ravel()[idx[pred]]=1
                    item['boundary_F1']=boundary54(rim,near,mask)
            elif g=='native':
                nc,_=graph.labels(pred)
                item['components']=nc-(len(idx)-n)
            if k in HIGH:
                reference=ref[rid][g]['standard'][k]
                for key in item.keys()&reference.keys()-{'new_tp','new_fp'}:assert item[key]==reference[key],(rid,g,k,key)
    return rec,objs
def evaluate54():
    cfg,primary=check54()
    fx.prior.init()
    rr={r['id']:r for r in get(OUT/'photos.json')}
    ll={(r['id'],r['kind'],r['index']):r for r in get(OUT/'lesions.json')}
    rows=[];objs=[]
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,(r,regions) in enumerate(pool.map(lambda r:assess54(r,cfg,rr,ll),cases51()),1):
            rows.append(r);objs.extend(regions)
            if i%20==0 or i==1:print(i,round(time.monotonic()-start,1))
    assert len(rows)==len(rr)==116 and len(objs)==len(ll)==3410
    save(RES54/'photos.json',rows)
    save(RES54/'lesions.json',objs)
    write54('photos.csv',[dict(id=r['id'],role=r['role'],method=k,grid=g,**z) for r in rows for g in GRIDS for k,z in r[g].items()])
    write54('lesions.csv',objs)
    print('done',primary)
if __name__=='__main__':evaluate54()
