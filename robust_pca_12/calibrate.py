"""Estimate spatial noise on 32 normals. Use another 32 only to calibrate the cutoffs."""
from background import *
ZONES=['robust','both']
def read_raw(r):
    f=ROOT/'raw'/r['image_id']
    details=get(f/'quality.json')
    assert details['identity']==dict(design=sha(ROOT/'design_ready.json'),source=r['sha256'],views=sha(ROOT/'views'/(r['sha256']+'.json')))
    assert details['archive']==sha(f/'features.npz')
    with np.load(f/'features.npz') as z:
        return {k:z[k] for k in z.files}
def full(x,mask):
    out=np.zeros_like(mask,dtype=x.dtype)
    out[mask]=x
    return out
def bands(field):
    return np.digitize(border(field)[field],[3,6,10,15,25,40,80])
def spatial(noise):
    sums={k:np.zeros(OD.shape,'f') for k in ZONES}
    counts={k:np.zeros(OD.shape,'f') for k in ZONES}
    profiles={k:np.zeros(8) for k in ZONES}
    totals={k:np.zeros(8) for k in ZONES}
    for r in noise:
        a=read_raw(r)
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
def standardized(values,k,bins,fov,noise):
    local=noise[k+'_base'][fov]
    profile=noise[k+'_edge'][bins]
    # Continuous, finite correction. There is no hard exclusion around the disc or vessels.
    scale=np.sqrt(.72*local**2+.28*profile**2)
    return values/np.maximum(scale,3.5)
def scores(a,noise):
    b=bands(a['fov'])
    return {k:(standardized(a[k],k,b,a['fov'],noise) if k in ZONES else a[k]) for k in KEYS}
def load_calibration():
    spec=get(ROOT/'calibration.json')
    assert spec['design']==sha(ROOT/'design_ready.json') and spec['code']==sha(Path(__file__))
    assert spec['noise_sha256']==sha(ROOT/'noise.npz')
    with np.load(ROOT/'noise.npz') as z:
        return spec['thresholds'],dict(z)
def main():
    design()
    noise,cal=split()
    if not (ROOT/'calibration.json').exists():
        ref=spatial(noise)
        np.savez_compressed(ROOT/'noise.npz',**ref)
        pix={k:[] for k in KEYS}
        for r in cal:
            a=read_raw(r)
            x=scores(a,ref)
            for k in KEYS:pix[k].append(x[k])
        q={k:float(np.quantile(np.concatenate(pix[k]),.995)) for k in KEYS}
        assert min(q.values())>0
        lock(ROOT/'calibration.json',dict(code=sha(Path(__file__)),design=sha(ROOT/'design_ready.json'),thresholds=q,
             noise_sha256=sha(ROOT/'noise.npz'),threshold_selection='pooled normal 99.5th percentile'))
    print(load_calibration()[0])
if __name__=='__main__':main()
