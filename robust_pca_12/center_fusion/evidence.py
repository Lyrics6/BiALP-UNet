"""Extract vascular geometry in native coordinates. No human centre is used."""
from pathlib import Path
import sys,os
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from quality import ROOT,BASIC,PROJECT,teacher,get,save,sha,lock,centers,np,cv2
RC=PROJECT/'retina_centers'
sys.path.insert(0,str(RC))
from retina_centers.arcades import estimate_arcades
from retina_centers.thick_vessels import thick_vessel_field
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
cv2.setNumThreads(1)
REF=get(ROOT/'quality_reference.json')
MEAN=get(BASIC/'centers/retina_centers/models/submission_centers_v1/config.json')['fovea_prior']['mean']

def info():
    for r in teacher():
        if r['duplicate_of']:continue
        points=[[float(r[k+'_x']),float(r[k+'_y'])] for k in ('od','fovea')]
        yield dict(file=str(RC/r['image_path']),sha=r['image_sha256'],points=points)
def read_pixels(r):
    assert sha(r['file'])==r['sha']
    with Image.open(r['file']) as pic:return np.array(pic.convert('RGB'))
def base(points,v,w,h):
    c=centers(v,np.array(points),REF)
    return dict(size=[w,h],network=points,stage=c,points=c['corrected'],radius=v['diameter']/2,views=v['points'])
def arcades(rgb,d):
    pos=np.array(d['points'])
    od=pos[0]
    w,h=d['size']
    R=d['radius']
    side=1 if od[0]<w/2 else -1
    ratio=768/max(w,h)
    small=cv2.resize(rgb,(round(w*ratio),round(h*ratio)),interpolation=cv2.INTER_AREA)
    field=small.max(axis=-1)>20
    green=small[:,:,1].astype('f')/255
    vessels=thick_vessel_field(green,field,R*ratio)
    strength=vessels['strength']
    fit=estimate_arcades(strength,od*ratio,R*ratio,side)
    yy,xx=np.indices(strength.shape,dtype=np.float32)
    u=side*(xx/ratio-od[0])/R
    t=(yy/ratio-od[1])/R
    # Retain a coarse OD-relative vessel density map for estimating the two arch orientations.
    sample=(u>-.25)&(u<1.35)&(abs(t)<1.0)
    def hist(z):
        return np.histogram2d(t[sample],u[sample],bins=(20,16),range=((-1,1),(-.25,1.35)),weights=z[sample])[0]
    count=hist(field)
    density=hist(strength)/np.maximum(count,30)
    energy=cv2.GaussianBlur(green,(0,0),R*ratio*.065)
    high=green-energy
    zone=(np.hypot(u-MEAN[0],t-MEAN[1])<.28)&field
    # Light and dark structure descriptors for audit only.
    local=np.percentile(high[zone],[1,10,90,99]).tolist() if zone.any() else [0.]*4
    return dict(**d,side=side,arc=fit,density=density.round(7).tolist(),support=(count>60).astype(int).tolist(),local=local)
def vascular_case(r):
    path=OUT/'vessels'/(r['sha']+'.json')
    if path.exists():return
    rgb=read_pixels(r)
    h,w=rgb.shape[:2]
    v=get(ROOT/'views'/(r['sha']+'.json'))
    d=base(r['points'],v,w,h)
    save(path,arcades(rgb,d))
def expert_models(device=None):
    from retina_centers.external_centers import ExternalCenterDetector
    from retina_centers.balanced_centers import BalancedCenterDetector
    return [BalancedCenterDetector(device=device),ExternalCenterDetector(device=device)]
def extra(rgb,models):
    bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    results=[]
    for model in models:
        p,debug=model.detect(bgr,return_debug=True)
        heat=debug['fovea_heatmap'].astype(float)
        results.append(dict(od=list(p.od_center),fovea=list(p.fovea_center),peak=float(heat.max())))
    return results
def main():
    items=list(info())
    assert len(items)==len({r['sha'] for r in items})==408
    lock(OUT/'input_lock.json',dict(assets={str(p.relative_to(PROJECT)):sha(p) for p in
        [ROOT/'views_config.json',ROOT/'quality.py',ROOT/'quality_reference.json',Path(__file__),RC/'retina_centers/arcades.py',
        RC/'retina_centers/thick_vessels.py',BASIC/'frozen_manifest.json']},images=[r['sha'] for r in items]))
    flags=[r for r in items if centers(get(ROOT/'views'/(r['sha']+'.json')),np.array(r['points']),REF)['risk'][1]>=.5]
    print('all',len(items),'review',len(flags),flush=True)
    with ProcessPoolExecutor(4) as pool:
        futures=[pool.submit(vascular_case,r) for r in flags+[r for r in items if r not in flags]]
        todo=[r for r in flags if not (OUT/'experts'/(r['sha']+'.json')).exists()]
        if todo:
            models=expert_models()
            for i,r in enumerate(todo):
                save(OUT/'experts'/(r['sha']+'.json'),extra(read_pixels(r),models))
                if i%10==0:print('network',i,flush=True)
        for i,f in enumerate(futures):
            f.result()
            if i%100==0:print('arcade',i,flush=True)
    print('complete')
if __name__=='__main__':main()
