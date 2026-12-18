"""Phase 3: spatially adaptive global and three masked local PCA predictors."""
from inputs import *
from fit_local import MODEL,SCALES,CENTER,OBS
from global_fit import Background,cached
from background import feature

ARMS=['local','blend','adaptive','contrast','detail']
GRID=np.max(np.abs(np.mgrid[-2:3,-2:3]),axis=0).ravel()
def outer_kernel(params):
    # Same learned 75x75 PCA, with the entire inner 45x45 region withheld.
    values=params['eigen15']
    floor=max(float(values[18:].mean()),1.)
    basis=params['basis15']*np.sqrt(np.maximum(values[:18]-floor,0))
    observed=basis[np.repeat(GRID==2,3)]
    return (observed@np.linalg.solve(observed.T@observed+np.eye(18)*floor,basis[CENTER].T)).astype('f')
def box(x,n):
    return cv2.boxFilter(x,-1,(n,n),normalize=False,borderType=cv2.BORDER_CONSTANT)
def masked_blur(x,field,sigma):
    return gauss(x*field,sigma)/np.maximum(gauss(field,sigma),.002)

def blind(rgb,confidence,size,params,outer=False):
    # At every output location, use 24 disjoint surrounding cells. None
    # intersects the center size-by-size cell, including along the FOV edge.
    mu=params['mean'+str(size)]
    cells=GRID>(1 if outer else 0)
    kernel=(outer_kernel(params) if outer else params['kernel'+str(size)]).reshape(-1,3,3)
    centers=mu[np.repeat(cells,3)].reshape(-1,3)
    h,w=confidence.shape
    z=np.dstack((rgb*confidence[:,:,None],confidence))
    blocks=box(z,size)
    ring=box(z,5*size)-(box(z,3*size) if outer else blocks)
    count=np.maximum(0,ring[:,:,3])
    ref=ring[:,:,:3]/np.maximum(count[:,:,None],.0001)
    support=np.clip(count/(len(kernel)*size*size),0,1)
    values=blocks[:,:,:3]/np.maximum(blocks[:,:,3:],.0001)
    trust=np.clip(blocks[:,:,3:]/(.65*size*size),0,1)
    # Replace absent observations with the mean of visible neighbors only.
    # Evaluate the pre-solved conditional PCA map at all positions.
    pad=2*size
    buf=np.pad(np.dstack((values*trust,trust)),((pad,pad),(pad,pad),(0,0)))
    y,x=np.mgrid[0:5,0:5].reshape(2,-1)*size
    out=np.zeros_like(ref)
    for j,(dy,dx) in enumerate(zip(y[cells],x[cells])):
        patch=buf[dy:dy+h,dx:dx+w]
        filled=patch[:,:,:3]+(1-patch[:,:,3:])*ref
        out+=cv2.transform(filled-centers[j],kernel[j].T.copy())
    out+=mu[CENTER]
    # Reduce extrapolation with sparse context.
    pred=ref+(out-ref)*np.clip(support[:,:,None]*2.5,0,1)
    pred[count<.001]=0
    return np.clip(pred,0,255),support

def structure_scores(a,c,bg,levels,valid):
    # Complement absolute residuals by checking sign and spatial consistency.
    rgb=c['rgb'].astype('f')
    f=a['fov']
    r,g,b=cv2.split(rgb-bg)
    near=rgb[:,:,1]-levels[0][:,:,1]
    mid=rgb[:,:,1]-levels[1][:,:,1]
    far=rgb[:,:,1]-levels[2][:,:,1]
    fine=gauss(near,.65)
    # Agreeing medium/large scales respond even when the innermost patch is affected.
    signed=.40*g+.24*mid+.21*far+.15*fine
    bright=np.maximum(signed,0)
    dark=np.maximum(-signed,0)
    # A sharp green change with little red change is more informative than
    # a broad illumination change shared by all three channels.
    chroma=np.maximum(0,np.abs(g)-.65*np.abs(r))
    fine_support=np.maximum(0,fine*np.sign(signed))
    raw=(1.12*bright+.94*dark)*.67+.19*chroma+.14*fine_support
    # Do not let the optic disc, field rim, or repaired pixels dominate.
    dist=border(f)
    rim=.18+.82*np.clip((dist-1)/18,0,1)
    anatomy=1-.40*np.exp(-.5*(OD/40)**2)
    repair=1-.32*gauss(a['repair_mask'].astype('f'),1.5)
    structure=raw*rim*anatomy*repair
    # Dark linear features often survive incomplete vessel repair. Measure
    # contrast in four opposite directions; downweight, never discard.
    signal=masked_blur(rgb[:,:,1],f,.85)
    buf=np.pad(signal,4,mode='edge')
    h,w=f.shape
    def at(i,j):return buf[4+i:4+i+h,4+j:4+j+w]
    darkest=np.minimum.reduce([.5*(at(i,j)+at(-i,-j)) for i,j in [(4,0),(0,4),(3,3),(3,-3)]])
    compact=np.clip((darkest-signal+1.5)/(np.abs(signed)+3),0,1)
    directional=np.where(signed<0,.69+.31*compact,1)
    # Use the observed detail level for limited adaptation to camera contrast.
    inside=valid&(dist>15)&(OD>52)
    scale=np.clip(np.quantile(np.abs(near[inside]),.75)/3.5,.78,1.5) if inside.any() else 1.
    detail=(.78*structure+.22*masked_blur(structure,valid,.95))*directional/scale
    return structure,detail.astype('f')

class AdaptivePCA:
    def __init__(self):
        cfg=get(MODEL/'fit.json')
        assert cfg['weights']==sha(MODEL/'local.npz')
        with np.load(MODEL/'local.npz') as z:self.params=dict(z)
        self.global_model=Background()
        self.reliability=self.global_model.pilot.blend*np.clip(
            self.global_model.model.training_coverage/.80,0,1)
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
        return dict(raw=raw,background=bg,blend=blend,guard=guard,local=local,global_rgb=global_rgb,valid=valid,local_ok=local_ok,
                    context=context,global_weight=alpha,global_ok=global_ok)
