"""Part 2. Fit a normal background with spatially varying evidence. No lesion masks here."""
from quality import *
from adaptive import Adaptive
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import time
KEYS=['pilot','quality','robust','both']
def warp(x,T,nearest=False):
    return cv2.warpAffine(x,T[:2],(1024,762),flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)
def intensity(rgb,bg):
    delta=rgb.astype('f')-bg
    return np.sqrt((delta**2).mean(axis=-1))
def feature(rgb,bg,fov):
    # Complement the RGB RMS with green contrast after removing slow illumination changes.
    diff=rgb[:,:,1].astype('f')-bg[:,:,1]
    low=gauss(diff*fov,7)/np.maximum(gauss(fov,7),.015)
    return .38*intensity(rgb,bg)+.62*abs(diff-.85*low)
class Background:
    def __init__(self):
        self.pilot=Adaptive()
        self.model=self.pilot.global_model
        self.ref=get(ROOT/'quality_reference.json')
        self.sub=self.model.support
        y,x=np.nonzero(self.sub)
        self.idx=(y%2==0)&(x%2==0)
        self.x,self.y=x[self.idx],y[self.idx]
        ind=np.repeat(self.idx,3)
        self.basis=self.model.components[:,ind].copy()
        self.mean=self.model.mean[ind].copy()
        self.identity=np.eye(len(self.basis),dtype='f')
    def fit(self,rgb,w,T):
        # Sample one quarter of the training grid. Transport only the predicted template back.
        back=np.linalg.inv(T)
        u,v=self.x,self.y
        x=(back[0,0]*u+back[0,1]*v+back[0,2]).astype('f')
        y=(back[1,0]*u+back[1,1]*v+back[1,2]).astype('f')
        def sample(arr):
            # remap has a 32767 pixel image-axis limit
            n=len(x)
            extra=(-n)%256
            xx=np.pad(x,(0,extra)).reshape(-1,256)
            yy=np.pad(y,(0,extra)).reshape(-1,256)
            return cv2.remap(arr,xx,yy,cv2.INTER_LINEAR).reshape((-1,)+arr.shape[2:])[:n]
        weight=sample(w)
        valid=sample((w>0).astype('f'))>.999
        weight*=valid
        if np.count_nonzero(weight)<100:raise ValueError('insufficient normal model support')
        vec=sample(rgb).astype('f').ravel()-self.mean
        def solve(wt):
            b=self.basis*np.repeat(wt,3)
            gram=b@self.basis.T
            ridge=1.e-3*max(1.e-4,np.trace(gram)/len(gram))
            return np.linalg.solve(gram+ridge*self.identity,b@vec)
        c=solve(weight)
        # Residual outliers should contribute less to the next normal estimate.
        for iteration in range(2):
            err=(vec-self.basis.T@c).reshape(-1,3)
            dist=np.sqrt((err**2).mean(1))
            scale=np.clip(np.median(dist[valid])*2.4,9.,23.)
            c=solve(weight/(1+(dist/scale)**2))
        buf=np.zeros_like(rgb,dtype='f')
        buf[self.sub]=(self.model.mean+self.model.components.T@c).reshape(-1,3)
        return np.clip(warp(buf,back),0,255)
    def pair(self,rgb,fov,weights,T,old):
        m=self.model
        transformed=warp(self.pilot.blend,np.linalg.inv(T))
        blend=np.minimum(transformed,self.pilot.blend)*fov
        # Use the very same visible-context local PCA for both, including the narrow transition.
        local,context,covered=self.pilot.peripheral(rgb,fov,fov&(blend<1))
        valid=fov&((blend==1)|(covered&(context>0)))
        def mix(global_bg,alpha):
            return np.clip(global_bg.astype('f')*alpha[:,:,None]+local*(1-alpha[:,:,None]),0,255)
        if old:
            g,_,_=m.reconstruct(rgb,fov)
        else:
            shift=warp(rgb,T)
            field=warp(fov.astype('f'),T)>.999
            g,_,support=m.reconstruct(shift,field)
            raw=np.zeros_like(g)
            raw[m.support]=g[m.support]
            g=warp(raw,np.linalg.inv(T))
        simple=mix(g,blend)
        robust=mix(self.fit(rgb,weights,T),blend)
        return simple,robust,valid
    def predict(self,a,views):
        check=stage1(a,views,self.ref)
        fov=a['fov']
        first,second,ok=self.pair(a['filled'],fov,fov.astype('f'),np.eye(3),True)
        fixed,last,ok2=self.pair(check['rgb'],fov,check['weights'],check['geometry'],False)
        scores=[intensity(a['filled'],first),intensity(check['rgb'],fixed),feature(a['filled'],second,ok),feature(check['rgb'],last,ok2)]
        for z,mask in zip(scores,[ok,ok2,ok,ok2]):
            z[~mask]=0
            assert np.isfinite(z).all()
        return dict(raw=dict(zip(KEYS,scores)),check=check,valid=ok,valid_new=ok2,
            early=np.rint(first).astype('uint8'),final=np.rint(last).astype('uint8'))
def init():
    global model
    threadpool_limits(limits=1)
    model=Background()
def compute(r):
    f=ROOT/'raw'/r['image_id']
    path=f/'features.npz'
    view=ROOT/'views'/(r['sha256']+'.json')
    identity=dict(views=sha(view),source=r['sha256'],design=sha(ROOT/'design_ready.json'))
    if (f/'quality.json').exists():
        stamp=get(f/'quality.json')
        assert stamp['archive']==sha(path)
        if stamp['identity']==identity:return
        # A prior interrupted run used the split protocol instead of the DDR preparation manifest.
        assert stamp['identity']['design']==sha(ROOT/'design.json') and r['source_dataset']!='DDR'
    a=load_stage(r)
    out=model.predict(a,get(view))
    f.mkdir(exist_ok=True,parents=True)
    mask=a['fov']
    np.savez_compressed(path,**{k:x[mask] for k,x in out['raw'].items()},valid=out['valid'][mask],
        valid_new=out['valid_new'][mask],fov=mask,matrix=a['matrix'])
    save(f/'quality.json',dict(identity=identity,archive=sha(path),details=out['check']['diagnostics']))
def design():
    import experiment as ex
    ref,cal=split()
    lock(ROOT/'design_ready.json',dict(code={str(p.relative_to(PROJECT)):sha(p) for p in
        [ROOT/x for x in ['quality.py','common.py','views.py','background.py','quality_reference.json']]+
        [DD/'protocol.json',DD/'manifest.json',PILOT/'adaptive.py',PILOT/'patch_basis.npz',EXT/'active_manifest_v2.json',EXT/'heldout_manifest_v2.json']},
        assets=ex.verify_frozen(),phases=KEYS,normal_reference=[r['image_id'] for r in ref],normal_threshold=[r['image_id'] for r in cal],
        scoring='Whole FOV per-photo AP, Dice, precision, recall. Pixels outside support score zero. Fixed .995 normal percentile separately per method.',
        focus='both vs pilot. Compare normal false positives within 36 px of OD, edges within 12 px, repair area. Full field and true lesion pixels near disc also reported.',
        splits={'normal_fit':124,'normal_noise':32,'normal_threshold':32,'normal_check_RFMiD':32,'DDR_development':80,'DDR_previous_confirmation':40}))
if __name__=='__main__':
    design()
    start=time.monotonic()
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for i,_ in enumerate(pool.map(compute,jobs()),1):
            if i%12==0 or i==1:print(i,'images',round(time.monotonic()-start,1),'s',flush=True)
