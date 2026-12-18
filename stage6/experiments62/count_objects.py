"""Evaluate all connected annotations at native resolution, for every arm and cut."""
from score import *
def per_image(r):
    key=r['key']
    with Image.open(r['ann']) as im:gt=np.array(im)
    old=mask_at(BASE/'runs'/key/'stable_native.png')
    box=get(CACHE/(key+'.json'))['box']
    _,_,w,h=box
    y,x=np.where(gt>0)
    grid=mapping(gt.shape[0],h)[y]*w+mapping(gt.shape[1],w)[x]
    idx=np.zeros(len(x),'i4')
    total=0
    for code in range(1,5):
        n,z=cv2.connectedComponents(np.uint8(gt==code),connectivity=8)
        keep=gt[y,x]==code
        idx[keep]=z[y[keep],x[keep]]+total
        total+=n-1
        del z
    area=np.bincount(idx)[1:]
    assert len(area)==total and area.min()>0
    p=old[y,x]
    def row(a,b,pred):
        hits=np.bincount(idx[pred],minlength=total+1)[1:]
        assert int(hits.sum())==photo[key,a,b]
        return dict(id=key,arm=a,budget=b,n=total,touched=int((hits>0).sum()),ge25=int((4*hits>=area).sum()),ge50=int((2*hits>=area).sum()))
    out=[row('5.6',0,p)]
    for arm in release_arms():
        s,cuts=prediction_values(r,arm)
        for b,c in zip(BUDGETS,cuts):
            out.append(row(tag(arm),b,p|(mask(s,c,box).ravel()[grid]>0)))
    return out
if __name__=='__main__':
    photo={(r['id'],r['arm'],float(r['budget'])):int(r['tp']) for r in table(H/'photos.csv') if r['group']=='TJ'}
    with ThreadPoolExecutor(3) as ex:
        rows=[v for group in ex.map(per_image,[r for r in sources() if r['role']=='TJ']) for v in group]
    assert len(rows)==len(photo)==60*49
    write(H/'object_photos.csv',rows)
    out=[]
    for a,b in dict.fromkeys((r['arm'],r['budget']) for r in rows):
        sel=[r for r in rows if (r['arm'],r['budget'])==(a,b)]
        assert len(sel)==60
        totals={k:sum(r[k] for r in sel) for k in ('n','touched','ge25','ge50')}
        assert totals['n']==2165
        out.append(dict(arm=a,budget=b,**totals))
        if b in [0,.004]:print(a,totals['touched'],totals['ge25'])
    write(H/'object_summary.csv',out)

