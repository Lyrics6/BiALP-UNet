"""Part 1. Calibrated geometric, colour and vessel-repair checks on a separate analysis copy."""
from common import *
import cv2
import preprocess
cv2.setNumThreads(1)
Y,X=np.ogrid[:762,:1024]
def distance(p):
    return np.hypot(X-p[0],Y-p[1]).astype('f')
OD=distance(TARGET[0])
FV=distance(TARGET[1])
def gauss(x,s):
    return cv2.GaussianBlur(x.astype('f'),(0,0),s)
def border(fov):
    return cv2.distanceTransform(fov.astype('uint8'),cv2.DIST_L2,5)
def midtones(rgb,fov):
    ok=(border(fov)>10)&(OD>38)
    if ok.sum()<200:ok=fov
    if ok.sum()<100:raise ValueError('Too little retina for colour checks')
    return np.percentile(rgb[ok][::3],[25,50,75],axis=0)
def split():
    normal=[r for r in jobs() if r['role']=='normal_calibration']
    ref,cal=[],[]
    for src in ['RFMiD','IDRiD']:
        group=sorted([r for r in normal if r['source_dataset']==src],key=lambda r:r['sha256'])
        ref+=group[::2]
        cal+=group[1::2]
    assert len(ref)==len(cal)==32
    return ref,cal
def readings(v):
    p=np.asarray(v['points'])
    ctr=np.median(p,axis=0)
    width=np.median(v['width'],axis=0)
    spread=np.quantile(np.linalg.norm(p-ctr,axis=-1),.8,axis=0)/v['diameter']
    return np.r_[width,spread,v['od_gap']]
def fit_quality():
    from methods import data
    normal=[r for r in get(EXT/'active_manifest_v2.json')['rows'] if r['role']=='normal_fit']
    assert len(normal)==124
    values=[]
    for r in normal:
        d=data(r,('filled','fov','repair_mask','vessel_mask','normalized'))
        m=d['fov']
        q=midtones(d['filled'],m)
        values.append(np.r_[q.ravel(),d['repair_mask'][m].mean(),d['vessel_mask'][m].mean(),(d['normalized'][m]==255).mean()])
    ids,cal=split()
    view=np.stack([readings(get(ROOT/'views'/(r['sha256']+'.json'))) for r in ids])
    median=np.median(view,axis=0)
    scale=np.maximum(1.4826*np.median(abs(view-median),axis=0),[.0018,.0018,.001,.0012,.002])
    limits=np.percentile(values,[2,50,98],axis=0)
    lock(ROOT/'quality_reference.json',dict(training_ids=[r['image_id'] for r in normal],typical=limits.tolist(),
         view_median=median.tolist(),view_scale=scale.tolist(),noise_reference=[r['image_id'] for r in ids],
         threshold_calibration=[r['image_id'] for r in cal],views_config=sha(ROOT/'views_config.json')))
    print('Normal colour and vessel statistics',limits[:,9:],'view stability',median,scale)
def centers(v,points,ref):
    d=float(v['diameter'])
    p=np.array(v['points'])
    points=np.asarray(points,float)
    med=np.median(p,axis=0)
    z=(readings(v)-ref['view_median'])/ref['view_scale']
    delta=np.linalg.norm(med-points,axis=1)/d
    risk=np.clip((np.maximum.reduce([z[:2],z[2:4],[z[4],0.],delta/[.002,.003]])-1.5)/3,0,1)
    if v['low_contrast']:risk=np.maximum(risk,.3)
    # Median consensus with a displacement cap. Never infer a centre from the residual.
    step=.6*(med-points)
    cap=d*np.array([.009,.022])
    step*=np.minimum(1.,cap/np.maximum(1.e-8,np.linalg.norm(step,axis=1)))[:,None]
    # A broad or conflicting heatmap warrants review, not a confident point replacement.
    step[risk>=.5]=0.
    new=points+step
    pair=new[1]-new[0]
    invalid=bool(pair[0]*(points[1,0]-points[0,0])<=0 or not .19<np.linalg.norm(pair)/d<.72 or
       abs(pair[1])>.44*np.linalg.norm(pair))
    if invalid:
        new=points.copy()
        risk[:]=1
    return dict(risk=risk.tolist(),corrected=new.tolist(),diameter=d,review=bool(max(risk)>=.5),
        displacement=(np.linalg.norm(new-points,axis=1)).tolist(),geometry_warning=invalid,
        low_contrast=bool(v['low_contrast']),width=readings(v)[:2].tolist(),scatter=readings(v)[2:4].tolist())
def stage1(a,views,ref):
    fov=a['fov']
    original=a['normalized']
    repaired=a['filled']
    mask=a['repair_mask']&fov
    vessel=a['vessel_mask']&fov
    if not np.array_equal(original[~mask],repaired[~mask]):raise ValueError('Unexpected change outside repair')
    review=centers(views,a['centers'],ref)
    # Matrix maps the original analysis canvas to the refined template. Image pixels stay fixed.
    change=preprocess.transform(review['corrected'],TARGET)@np.linalg.inv(a['matrix'])
    if np.linalg.det(change[:2,:2])<=0 or not .90<np.linalg.norm(change[:2,0])<1.10:
        change=np.eye(3)
        review.update(review=True,geometry_warning=True,risk=[1.,1.],corrected=a['centers'].tolist(),displacement=[0.,0.])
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
if __name__=='__main__':fit_quality()
