"""Isolated third-stage ablations. No change to the locked first three versions."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from phase3 import *
sys.path.insert(0,str(HERE.parent))
from predict import verify_model,settings,heat,Upstream
from calibrate import standardized,bands,full
from generate import read
from probe import inject,measure
from concurrent.futures import ProcessPoolExecutor
import time

class ExposedPCA(AdaptivePCA):
    # Same computation as phase3.AdaptivePCA. Retain intermediate estimates
    # to avoid recomputing local kernels and test parity against the archive.
    def predict(self,a,c,global_rgb=None):
        f=a['fov']
        if not f.any():raise ValueError('Empty retinal field')
        if global_rgb is None:global_rgb=self.global_model.fit(c['rgb'],c['weights'],c['geometry'])
        y,x=np.nonzero(f)
        region=np.s_[y.min():y.max()+1,x.min():x.max()+1]
        rgb=c['rgb'][region].astype('f')
        confidence=c['weights'][region].copy()
        confidence[~f[region]]=0
        models=[]
        evidence=[]
        for size in SCALES:
            z,s=blind(rgb,confidence,size,self.params)
            img=np.zeros_like(global_rgb)
            img[region]=z
            models.append(img)
            weight=np.zeros(f.shape,'f')
            weight[region]=s
            evidence.append(weight)
        context=np.maximum.reduce(evidence)
        local_ok=(context>1e-5)&f
        global_ok=(self.reliability>0)&f
        valid=local_ok|global_ok
        # Smooth illumination: use a wider ring. In complex anatomy,
        # reduce the weight of the widest scale if neighboring models disagree.
        disagreement=np.abs(models[0][:,:,1]-models[2][:,:,1])
        smooth=1/(1+(disagreement/12)**2)
        weights=[evidence[0]*(.30-.18*smooth),evidence[1]*.40,evidence[2]*(.30+.18*smooth)]
        den=np.maximum(np.sum(weights,axis=0),1.e-8)
        local=sum(m*w[:,:,None] for m,w in zip(models,weights))/den[:,:,None]
        local[~local_ok]=0
        delta=np.sqrt(np.mean((global_rgb-local)**2,axis=-1))
        agreement=1/(1+(delta/20)**2)
        alpha=self.reliability*(.14+.27*agreement)*(1-.60*c['geometry_risk'])
        alpha*=1+.42*(1-np.minimum(1,context*2))
        alpha=np.where(global_ok,np.where(local_ok,np.clip(alpha,0,.65),1.),0).astype('f')
        blend=alpha[:,:,None]*global_rgb+(1-alpha[:,:,None])*local
        # A larger abnormality may span the context of the narrow predictors.
        # Trust the withheld-region estimate when it and the global fit
        # independently disagree with the narrow context in the same direction.
        wide,s=blind(rgb,confidence,15,self.params,outer=True)
        broad=np.zeros_like(local)
        broad[region]=wide
        availability=np.zeros_like(alpha)
        availability[region]=np.clip(s/.55,0,1)
        gap=local[:,:,1]-broad[:,:,1]
        global_gap=local[:,:,1]-global_rgb[:,:,1]
        corroboration=np.clip(np.sign(gap)*global_gap/10,0,1)
        consistency=np.where(global_ok,corroboration,.50)
        guard=availability*np.clip((np.abs(gap)-4)/11,0,1)*(.15+.75*consistency)*local_ok
        bg=blend+((1-alpha)*guard)[:,:,None]*(broad-local)
        bg=np.clip(bg,0,255)
        bg[~valid]=0
        raw=dict(local=feature(c['rgb'],local,local_ok),blend=feature(c['rgb'],blend,valid),adaptive=feature(c['rgb'],bg,valid))
        raw['contrast'],raw['detail']=structure_scores(a,c,bg,models,valid)
        for k,v in raw.items():
            v[~(local_ok if k=='local' else valid)]=0
            assert np.isfinite(v).all()
        context[~f]=0
        return dict(models=models,broad=broad,availability=availability,raw=raw,background=bg,blend=blend,guard=guard,local=local,global_rgb=global_rgb,valid=valid,local_ok=local_ok,
                    context=context,global_weight=alpha,global_ok=global_ok)


def ramp(x,lo,hi):
    return np.clip((x-lo)/(hi-lo),0,1).astype('f')

def large(a,c,z):
    f=a['fov']
    rgb=c['rgb'].astype('f')
    weights=c['weights']*f
    # Read only the ring outside a 65-pixel square to check larger abnormalities.
    sums=np.dstack((rgb*weights[:,:,None],weights))
    ring=box(sums,103)-box(sums,65)
    n=ring[:,:,3]
    wide=ring[:,:,:3]/np.maximum(1,n[:,:,None])
    support=ramp(n/(103**2-65**2),.16,.57)
    inner=z['broad']
    far=inner+.58*support[:,:,None]*(wide-inner)
    old=z['background']
    glob=z['global_rgb']
    center=masked_blur(rgb[:,:,1],f,2.4)
    delta=center-far[:,:,1]
    sign=np.sign(delta)
    outer_support=ramp(sign*(center-inner[:,:,1]),3,13)
    global_support=ramp(sign*(center-glob[:,:,1]),2,14)
    strong=np.where(z['global_ok'],global_support,.42)
    # A full, smooth blob should be brighter/darker than its surroundings in
    # several estimates. Only correct background drift in the same direction.
    copied=sign*(old[:,:,1]-far[:,:,1])
    gate=(outer_support*ramp(abs(delta),5,16)*ramp(copied,.5,5)*
        (.2+.8*strong)*z['availability']*ramp(border(f),8,30)*
        (1-.88*np.exp(-.5*(OD/41)**2))*z['valid'])
    updated=np.clip(old+gate[:,:,None]*(far-old),0,255).astype('f')
    updated[~z['valid']]=0
    response=structure_scores(a,c,updated,z['models'],z['valid'])[1]
    response[~z['valid']]=0
    return updated,response,gate

def compact_dark(a,c,z):
    f=a['fov']
    g=c['rgb'][:,:,1].astype('f')
    # Look for a central depression with a brighter ring in multiple directions.
    # Vessel-like dark lines tend to have at least one dark opposing pair.
    center=masked_blur(g,f,.65)
    peak=np.zeros_like(g)
    inside=z['valid']&(border(f)>15)&(OD>52)
    fine=g-z['models'][0][:,:,1]
    scale=np.clip(np.quantile(abs(fine[inside]),.75)/3.5,.78,1.5) if inside.any() else 1.
    h,w=g.shape
    for radius,sigma in [(3,.65),(6,1.1),(10,1.8)]:
        blur=masked_blur(g,f,sigma)
        pad=np.pad(blur,radius,mode='edge')
        def sample(y,x):
            return pad[radius+y:radius+y+h,radius+x:radius+x+w]
        pairs=[]
        for theta in np.arange(6)*np.pi/6:
            i,j=round(radius*np.sin(theta)),round(radius*np.cos(theta))
            pairs.append(.5*(sample(i,j)+sample(-i,-j)))
        line=np.minimum.reduce(pairs)
        avg=sum(pairs)/6
        depth=np.maximum(0,avg-(.58*center+.42*blur))
        roundness=ramp((line-blur+1)/(depth+2),.10,.78)
        support=ramp(np.minimum(z['models'][2][:,:,1],z['background'][:,:,1])-g,1,8)
        current=depth*(.25+.75*roundness)*(.4+.6*support)
        peak=np.maximum(peak,current)
    factor=(1-.72*gauss(a['repair_mask'].astype('f'),1.2))*(1-.72*np.exp(-.5*(OD/37)**2))*ramp(border(f),4,17)
    dark=peak*factor/scale
    dark[~z['valid']]=0
    return dark.astype('f')

def signals(model,a,c,global_rgb=None):
    z=model.predict(a,c,global_rgb)
    bg,score,gate=large(a,c,z)
    dark=compact_dark(a,c,z)
    return dict(base=z['raw']['detail'],large=score,dark=dark),z,bg,gate

def scale_signals(data,f,q,n):
    bins=bands(f)
    return {k:standardized(v,'detail',bins,f,n)/q['detail'] for k,v in data.items()}

def combine(data,wa,wb):
    original=data['base']
    large=data['large']
    dark=data['dark']
    x=original+wa*(large-original)
    # Compact, independently dark pixels receive extra support. Saturate the
    # contribution to reduce isolated high-frequency artifacts.
    return x+wb*np.minimum(.95,dark)*ramp(dark,.15,.54)

def init():
    global model,q,n
    threadpool_limits(1)
    model=ExposedPCA()
    q,n=settings()

def compute(r):
    dest=HERE/'cache'/r['image_id']
    if (dest/'stamp.json').exists():
        stamp=get(dest/'stamp.json')
        assert stamp['config']==sha(HERE/'design.json') and stamp['sha']==sha(dest/'data.npz')
        return
    a,c=get_input(r)
    f=a['fov']
    raw,z,bg,gate=signals(model,a,c,cached(r,f))
    old=read(r)
    assert np.array_equal(old['fov'],f) and np.array_equal(z['valid'][f],old['valid'])
    err=float(np.max(abs(raw['base'][f]-old['detail'])))
    assert err<.0001,err
    scaled=scale_signals({k:v[f] for k,v in raw.items()},f,q,n)
    stats=dict(id=r['image_id'],config=sha(HERE/'design.json'),source=r['sha256'],parity=err,
               protected_fraction=float((gate[f]>.1).mean()))
    if r['role']=='round_holdout':
        inj,labels,dots=inject(c,f,r['sha256'])
        test=model.predict(a,inj)
        after=large(a,inj,test)[0]
        stats['probe']={k:measure(c,inj,b1,b2,z['valid'],labels,dots) for k,b1,b2 in
             [('base',z['background'],test['background']),('large',bg,after)]}
    dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/'data.npz',**scaled,fov=f,matrix=a['matrix'])
    stats['sha']=sha(dest/'data.npz')
    save(dest/'stamp.json',stats)

def fetch(r):
    d=HERE/'cache'/r['image_id']
    stamp=get(d/'stamp.json')
    assert stamp['config']==sha(HERE/'design.json') and stamp['source']==r['sha256'] and stamp['sha']==sha(d/'data.npz')
    with np.load(d/'data.npz') as z:return dict(z)
if __name__=='__main__':
    assert verify_model()=='detail'
    lock(HERE/'design.json',dict(code=sha(__file__),source=sha(OUT/'verification.json'),base=sha(MODEL/'selection.json'),
        arms=['base','large','dark','both'],large=[.5,1.],dark=[.2,.4,.6,.8],
        scoring='Frozen spatial noise, primary pooled 99.5% normal calibration per arm, secondary frozen threshold. Fixed full FOV.',
        selection='Individually select large and dark strength by mean of overall Dice and targeted recall on 80 development photos. For large use union components >=100 px, dark average MA and HE. Combine unmodified. Evaluate earlier confirmation separately.'))
    order={'normal_calibration':0,'lesion_dev':1,'lesion_confirm':2,'geometry_example':3,'round_holdout':4}
    with ProcessPoolExecutor(5,initializer=init) as pool:
        for i,_ in enumerate(pool.map(compute,sorted(cases(),key=lambda r:order[r['role']])),1):
            if i%20==0 or i==1:print('Processed',i,flush=True)
    print('Done',i)
