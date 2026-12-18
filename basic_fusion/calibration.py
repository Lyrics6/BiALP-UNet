"""Secondary recalibration on the original two groups of 32 normals only."""
from stages import RUN,read_new,STAGES,sha,get,lock,split,np,OD,gauss,Path
from calibrate import bands,ZONES,scores,KEYS,load_calibration
from conservative import background_level,combined,ratios_from

def spatial(noise):
    sums={k:np.zeros(OD.shape,'f') for k in ZONES}
    counts={k:np.zeros(OD.shape,'f') for k in ZONES}
    profiles={k:np.zeros(8) for k in ZONES}
    totals={k:np.zeros(8) for k in ZONES}
    for r in noise:
        a=read_new(r)
        fov=a['fov']
        b=bands(fov)
        for k in ZONES:
            ok=a['valid_new' if k=='both' else 'valid']
            val=np.minimum(42,a[k])**2
            sums[k][fov]+=val*ok
            counts[k][fov]+=ok
            profiles[k]+=np.bincount(b,weights=val*ok,minlength=8)
            totals[k]+=np.bincount(b,weights=ok.astype(float),minlength=8)
    fitted={}
    for k in ZONES:
        typical=float(sums[k].sum()/counts[k].sum())
        # Shrink towards a field-wide estimate where normal observations are sparse.
        base=np.sqrt((gauss(sums[k],5)+2*typical)/(gauss(counts[k],5)+2))
        edge=np.sqrt((profiles[k]+500*typical)/(totals[k]+500))
        fitted[k+'_base']=base.astype('f')
        fitted[k+'_edge']=edge.astype('f')
    return fitted

def settings(recalibrated=False):
    if not recalibrated:
        q,n=load_calibration()
        return q,n,get(STAGES/'conservative.json')['normal']
    cfg=get(RUN/'calibration.json')
    assert cfg['noise_sha256']==sha(RUN/'noise.npz') and cfg['design']==sha(RUN/'protocol.json')
    with np.load(RUN/'noise.npz') as z:return cfg['thresholds'],dict(z),cfg['normal']

def fit():
    ref,cal=split()
    assert not set(r['sha256'] for r in ref)&set(r['sha256'] for r in cal)
    identity={r['image_id']:sha(RUN/'raw'/r['image_id']/'quality.json') for r in ref+cal}
    if (RUN/'calibration.json').exists():
        cfg=get(RUN/'calibration.json')
        assert identity==cfg['identity'] and cfg['code']==sha(__file__)
        return settings(True)[0]
    n=spatial(ref)
    pix={k:[] for k in KEYS}
    for r in cal:
        x=scores(read_new(r),n)
        for k in KEYS:pix[k].append(x[k])
    q={k:float(np.quantile(np.concatenate(pix[k]),.995)) for k in KEYS}
    assert min(q.values())>0
    levels=[]
    for r in cal:
        a=read_new(r)
        levels.append(background_level(ratios_from(a,q,n),a['fov']))
    np.savez_compressed(RUN/'noise.npz',**n)
    lock(RUN/'calibration.json',dict(code=sha(__file__),design=sha(RUN/'protocol.json'),identity=identity,
        noise_sha256=sha(RUN/'noise.npz'),thresholds=q,normal=float(np.median(levels)),
        reference=[r['image_id'] for r in ref],thresholds_from=[r['image_id'] for r in cal]))
    return q

def score_maps(a,params):
    q,n,typical=params
    x=scores(a,n)
    ratios={k:z/q[k] for k,z in x.items()}
    x['conservative']=combined(ratios,a['fov'],typical)[0]
    return x,{**q,'conservative':1.}

if __name__=='__main__':print('Frozen',settings()[0],'Recalibrated',fit())
