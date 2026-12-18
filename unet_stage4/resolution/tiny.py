"""Secondary native-coordinate sensitivity for small MA components."""
from metrics41 import *
def one(r,cuts):
    a,v,meta=read(r,cuts,True)
    shape=tuple(meta[960]['shape'])
    row=r if r['role']=='fresh' else fx.prior.dd[r['image_id']]
    with Image.open(row['annotations']['MA']) as im:mask=np.asarray(im.convert('L'))>0
    rec=dict(id=r['image_id'],role=r['role'],bins={})
    if not mask.any():return rec
    f=np.asarray(Image.fromarray(a['fov'].astype('uint8')).transform(shape,Image.Transform.AFFINE,tuple(a['matrix'][:2].ravel()),resample=Image.Resampling.NEAREST))>0
    cnt,labels,stats,centers=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    ys,xs=np.nonzero(mask&f)
    if len(xs)==0:return rec
    lab=labels[ys,xs]
    size=np.bincount(lab,minlength=cnt)
    projected=2*np.sqrt(stats[:,cv2.CC_STAT_AREA]/np.pi)*960/max(shape)
    groups=dict(tiny=(projected<=3),larger=(projected>3))
    hits={}
    for k,arr in v.items():
        h,w=arr.shape
        # Bilinear interpolation at the same pixel centers as resize, evaluated only on annotated MA pixels.
        x=(xs+.5)*w/shape[0]-.5
        y=(ys+.5)*h/shape[1]-.5
        x0=np.floor(x).astype(int);y0=np.floor(y).astype(int)
        dx=x-x0;dy=y-y0
        sample=lambda i,j:arr[(y0+i).clip(0,h-1),(x0+j).clip(0,w-1)]
        p=(1-dy)*((1-dx)*sample(0,0)+dx*sample(0,1))+dy*((1-dx)*sample(1,0)+dx*sample(1,1))
        hits[k]=np.bincount(lab[p>cuts[k]],minlength=cnt)
    for name,selected in groups.items():
        region=selected&(size>0)
        if not region.any():continue
        rec['bins'][name]=dict(n=int(region.sum()),pixels=int(size[region].sum()),metrics={k:dict(
           pixel=float(hit[region].sum()/size[region].sum()),covered25=int((hit[region]>=.25*size[region]).sum())) for k,hit in hits.items()})
    return rec
def main():
    fx.prior.init()
    cfg=get(RESULT/'selection.json')
    rows=[one(r,cfg['cut']) for r in fx.old.cohorts() if r['role'] in ['fresh','lesion_confirm']]
    save(RESULT/'ma_per_photo.json',rows)
    summary={}
    for role in ['fresh','lesion_confirm']:
        summary[role]={}
        for name in ['tiny','larger']:
            subset=[r['bins'][name] for r in rows if r['role']==role and name in r['bins']]
            assert subset
            n=sum(r['n'] for r in subset)
            v=summary[role][name]=dict(images=len(subset),components=n,stats={})
            for k in KEYS:
                ms=[r['metrics'][k] for r in subset]
                v['stats'][k]=dict(macro_pixel=float(np.mean([s['pixel'] for s in ms])),covered25=sum(s['covered25'] for s in ms),fraction=sum(s['covered25'] for s in ms)/n)
            print(role,name,len(subset),n,[(k,round(s['macro_pixel'],4),s['covered25']) for k,s in v['stats'].items()])
    save(RESULT/'ma_summary.json',summary)
if __name__=='__main__':main()
