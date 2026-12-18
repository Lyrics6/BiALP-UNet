"""Re-run phases 1 and 2 after moving center correction upstream, before resampling."""
from pipeline import HOME,STAGES,choose
from prepare import RUN,cases
from quality import *
from background import Background,feature,intensity,KEYS,threadpool_limits
import time
def aligned_quality(a,decision,ref):
    fov=a['fov']
    original=a['normalized']
    repaired=a['filled']
    mask=a['repair_mask']&fov
    vessel=a['vessel_mask']&fov
    if not np.array_equal(original[~mask],repaired[~mask]):raise ValueError('Unexpected change outside repair')
    # The full transform has already been applied to the original RGB pixels.
    review=decision['stage'].copy()
    assert np.allclose(a['centers'],choose(decision),atol=1e-6)
    assert np.allclose(a['matrix'],preprocess.transform(a['centers'],TARGET))
    review.update(corrected=a['centers'].tolist(),
                  displacement=np.linalg.norm(a['centers']-decision['original'],axis=1).tolist())
    change=np.eye(3)
    # Only questionable thick fills and bright structures are blended back. Keep the original evidence.
    thickness=border(mask)
    diff=original[:,:,1].astype('f')-repaired[:,:,1].astype('f')
    he=a.get('hemorrhage_score',np.zeros(fov.shape,'f'))
    bright=np.clip((diff-5)/14,0,1)
    wide=np.clip((thickness-2)/3,0,1)
    doubt=mask*np.maximum.reduce([wide*.6,bright,he])
    restore=np.maximum(.85*bright,.55*wide)*mask
    clean=repaired.astype('f')+restore[:,:,None]*(original.astype('f')-repaired)
    # Bounded interquartile adjustment, learned exclusively on normal photographs.
    limits=np.array(ref['typical'])
    expected=limits[1,:9].reshape(3,3)
    q=midtones(repaired,fov)
    gain=np.clip((expected[2]-expected[0])/np.maximum(q[2]-q[0],2),.86,1.14)
    offset=np.clip(expected[1]-q[1],-8,8)
    change_rgb=(clean-q[1])*(gain-1)+offset
    before=clean.copy()
    adjusted=np.clip(clean+.55*change_rgb,0,255)
    adjusted[~fov]=0
    color_clip=(original==255).any(axis=-1)
    # The weights affect normal-model fitting only, not the evaluated field.
    dist=border(fov)
    r_od,r_fv=review['risk']
    geo=np.maximum(r_od*np.exp(-.5*(OD/49)**2),r_fv*np.exp(-.5*(FV/62)**2))
    art=np.maximum(.36*mask,.3*vessel)+.52*doubt
    weights=(1-.7*geo)*(1-np.clip(art,0,.90))*(1-.22*color_clip)*(1-.82*he)
    weights*=.18+.82*np.clip((dist-2)/12,0,1)
    weights=np.where(fov,np.clip(weights,.035,1),0).astype('f')
    frac=[float(mask[fov].mean()),float(vessel[fov].mean()),float((original[fov]==255).mean())]
    warnings=[s for j,s in enumerate(['repair_area','vessel_area','color_saturation']) if not limits[0,9+j]<=frac[j]<=limits[2,9+j]]
    if review['review']:warnings.append('landmark_unstable')
    if review['low_contrast']:warnings.append('low_contrast')
    diag=dict(centers=review,warnings=warnings,repair_fraction=frac[0],vessel_fraction=frac[1],saturation=frac[2],
        restored_pixels=int((restore>0).sum()),color_mean_abs_change=float(abs(before-adjusted)[fov].mean()),
        weight_mean=float(weights[fov].mean()),adjustment_matrix=change.tolist())
    return dict(rgb=np.rint(adjusted).astype('uint8'),weights=weights,geometry=change,repair_doubt=doubt,
                restored=restore>0,geometry_risk=geo,diagnostics=diag)

class AlignedBackground(Background):
    def predict(self,a,decision):
        check=aligned_quality(a,decision,self.ref)
        fov=a['fov']
        first,second,ok=self.pair(a['filled'],fov,fov.astype('f'),np.eye(3),True)
        fixed,last,ok2=self.pair(check['rgb'],fov,check['weights'],check['geometry'],False)
        scores=[intensity(a['filled'],first),intensity(check['rgb'],fixed),feature(a['filled'],second,ok),feature(check['rgb'],last,ok2)]
        for z,mask in zip(scores,[ok,ok2,ok,ok2]):
            z[~mask]=0
            assert np.isfinite(z).all()
        return dict(raw=dict(zip(KEYS,scores)),check=check,valid=ok,valid_new=ok2,
            early=np.rint(first).astype('uint8'),final=np.rint(last).astype('uint8'))

def pack(a,out):
    f=a['fov']
    return dict(fov=f,matrix=a['matrix'],valid=out['valid'][f],valid_new=out['valid_new'][f],
                **{k:v[f] for k,v in out['raw'].items()})

def prepared(r,fields=None):
    folder=RUN/'prepared'/r['image_id']
    meta=get(folder/'metadata.json')
    coord=RUN/'centers'/(r['image_id']+'.json')
    assert meta['identity']==dict(design=sha(RUN/'protocol.json'),coordinates=sha(coord))
    assert meta['center_mode']=='full' and meta['center_decision']==get(coord)
    assert meta['source_sha256']==r['sha256'] and meta['stages_sha256']==sha(folder/'stages.npz')
    assert meta['outside_repair_max_abs_change']==0
    with np.load(folder/'stages.npz') as z:
        return {k:z[k] for k in (fields or z.files)},meta['center_decision']

def identity(r):
    return dict(source=r['sha256'],metadata=sha(RUN/'prepared'/r['image_id']/'metadata.json'),
                stages=sha(Path(__file__)),design=sha(RUN/'protocol.json'))

def read_new(r):
    folder=RUN/'raw'/r['image_id']
    meta=get(folder/'quality.json')
    assert meta['identity']==identity(r) and meta['archive']==sha(folder/'features.npz')
    with np.load(folder/'features.npz') as z:return dict(z)

def compute(model,r):
    folder=RUN/'raw'/r['image_id']
    if (folder/'quality.json').exists():
        read_new(r)
        return
    a,d=prepared(r)
    out=model.predict(a,d)
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'features.npz',**pack(a,out))
    save(folder/'quality.json',dict(identity=identity(r),archive=sha(folder/'features.npz'),
                                  details=out['check']['diagnostics']))
    if r['role']=='geometry_example':
        from PIL import Image
        Image.fromarray(out['final']).save(folder/'background.png')

def main():
    threadpool_limits(limits=1)
    model=AlignedBackground()
    start=last=time.monotonic()
    todo=cases()
    n=0
    while todo:
        ready=[r for r in todo if (RUN/'prepared'/r['image_id']/'metadata.json').exists()]
        if not ready:
            if '--follow' not in sys.argv or time.monotonic()-last>360:
                raise RuntimeError('Missing upstream data: '+todo[0]['image_id'])
            time.sleep(2)
        for r in ready:
            compute(model,r)
            todo.remove(r)
            last=time.monotonic()
            n+=1
            if n==1 or n%20==0 or not todo:print('PCA',n,round(last-start,2),flush=True)
if __name__=='__main__':main()
