"""Independent check using full-size OpenCV resize rather than sampling sparse coordinates."""
from metrics41 import *
def audit(r):
    a,v,meta=read(r,KEYS,True)
    w,h=meta[960]['shape']
    row=r if r['role']=='fresh' else fx.prior.dd[r['image_id']]
    with Image.open(row['annotations']['MA']) as im:target=np.uint8(np.asarray(im.convert('L'))>0)
    if not target.any():return None
    f=np.asarray(Image.fromarray(a['fov'].astype('uint8')).transform((w,h),Image.Transform.AFFINE,tuple(a['matrix'][:2].ravel()),resample=Image.Resampling.NEAREST))>0
    n,labels=cv2.connectedComponents(target,connectivity=8)
    small=np.bincount(labels.ravel())<=np.pi*(1.5*max(w,h)/960)**2
    small[0]=False
    idx=np.nonzero(small[labels]&f)
    if not idx[0].size:return None
    scores={k:cv2.resize(x,(w,h),interpolation=cv2.INTER_LINEAR)[idx] for k,x in v.items()}
    return dict(role=r['role'],n=len(np.unique(labels[idx])),pixels=len(idx[0]),max_score={k:float(z.max()) for k,z in scores.items()},hits={k:int((z>.7).sum()) for k,z in scores.items()})
if __name__=='__main__':
    fx.prior.init()
    cases=[r for r in fx.old.cohorts() if r['role'] in ['fresh','lesion_confirm']]
    with ThreadPoolExecutor(2) as pool:rows=list(filter(None,pool.map(audit,cases)))
    primary=get(RESULT/'ma_summary.json')
    cuts=get(RESULT/'selection.json')['cut']
    assert set(cuts.values())=={.7}
    summary={}
    for role in ['fresh','lesion_confirm']:
        group=[r for r in rows if r['role']==role]
        n=sum(r['n'] for r in group)
        assert n==primary[role]['tiny']['components']
        summary[role]=dict(images=len(group),components=n,pixels=sum(r['pixels'] for r in group),peak={k:max(r['max_score'][k] for r in group) for k in KEYS},
           hits={k:sum(r['hits'][k] for r in group) for k in KEYS})
        for k in KEYS:assert (summary[role]['hits'][k]==0)==(primary[role]['tiny']['stats'][k]['macro_pixel']==0)
    print(summary)
    save(RESULT/'ma_audit.json',summary)
