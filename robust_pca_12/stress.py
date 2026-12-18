"""Synthetic perturbations of the same normal photos, with no label-based selection."""
from calibrate import *
TYPES=('fovea_5pct','missing_fill','channel_shift')
def init_test():
    global model,q,noise
    threadpool_limits(limits=1)
    model=Background()
    q,noise=load_calibration()
def perturb(a,v,kind,sign):
    b={k:x.copy() for k,x in a.items()}
    T=np.eye(3)
    if kind=='fovea_5pct':
        b['centers'][1,1]+=sign*.05*v['diameter']
        b['matrix']=preprocess.transform(b['centers'],TARGET)
        T=b['matrix']@np.linalg.inv(a['matrix'])
        for k,x in a.items():
            if x.shape[:2]!=a['fov'].shape:continue
            b[k]=warp(x.astype('uint8'),T,True)>0 if x.dtype==bool else warp(x,T)
        b['fov']=warp(a['fov'].astype('f'),T)>.999
        for k in ['filled','normalized','vessel_mask','repair_mask','hemorrhage_score']:
            b[k][~b['fov']]=0
        b['repair_mask']|=np.any(b['filled']!=b['normalized'],axis=-1)
    if kind=='missing_fill':
        half=Y<380 if sign>0 else Y>=380
        b['filled']=np.where(half[:,:,None],b['normalized'],b['filled'])
        for k in ['vessel_mask','repair_mask']:b[k]&=~half
    if kind=='channel_shift':
        for k in ['normalized','filled']:
            b[k]=np.clip(a[k].astype(float)+sign*np.array([8,-9,6]),0,255).astype('uint8')
            b[k][~a['fov']]=0
    return b,T
def one(r):
    a=load_stage(r)
    v=get(ROOT/'views'/(r['sha256']+'.json'))
    base=read_raw(r)
    f=a['fov']
    baseline=scores(base,noise)
    out=[]
    for kind in TYPES:
        b,T=perturb(a,v,kind,1 if int(r['sha256'],16)%2==0 else -1)
        inv=np.linalg.inv(T)
        c=model.predict(b,v)
        g=b['fov']
        s=scores(dict(fov=g,**{k:z[g] for k,z in c['raw'].items()}),noise)
        overlap=(border(f)>10)&(warp(border(g),inv)>10)&full(base['valid']&base['valid_new'],f)&(warp((c['valid']&c['valid_new']).astype('f'),inv)>.99)
        assert overlap.sum()>.55*f.sum()
        row=dict(id=r['image_id'],kind=kind,common=int(overlap.sum()),methods={})
        for k in KEYS:
            x=full(baseline[k],f)[overlap]/q[k]
            y=warp(full(s[k],g),inv)[overlap]/q[k]
            row['methods'][k]=dict(flips=float(((x>1)!=(y>1)).mean()),
                absolute_change=float(abs(x-y).mean()),before=float((x>1).mean()),after=float((y>1).mean()))
        out.append(row)
    return out
if __name__=='__main__':
    rows=[r for r in jobs() if r['role']=='round_holdout']
    assert len(rows)==32
    with ProcessPoolExecutor(4,initializer=init_test) as pool:
        result=[r for group in pool.map(one,rows) for r in group]
    summary={}
    for kind in TYPES:
        summary[kind]={}
        for k in KEYS:
            group=[r['methods'][k] for r in result if r['kind']==kind]
            summary[kind][k]={f:float(np.mean([r[f] for r in group])) for f in group[0]}
        print(kind,{k:round(100*m['flips'],4) for k,m in summary[kind].items()})
    save(ROOT/'results'/'stress.json',dict(n=32,summary=summary,rows=result))
