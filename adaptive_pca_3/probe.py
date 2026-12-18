"""Paired synthetic perturbation at fixed geometry and fixed quality weights.
A diagnostic for copying, not segmentation ground truth or clinical performance.
"""
from inputs import *
from global_fit import Background
import time
PROBE=OUT/'probe_data'
def checks():
    return [r for r in jobs() if r['role']=='round_holdout']
def inject(c,f,seed):
    rgb=c['rgb'].astype('f')
    h,w=f.shape
    y,x=np.ogrid[:h,:w]
    rng=np.random.default_rng(int(seed[:12],16))
    space=(border(f)>30)&(OD>52)&(c['weights']>.5)
    labels=np.zeros_like(f,'uint8')
    dots=[]
    for i,(rad,sign) in enumerate([(12,1),(12,-1),(5,1),(5,-1),(2,1),(2,-1)],1):
        yy,xx=np.nonzero(space)
        if not len(yy):raise ValueError('Insufficient injection sites')
        pos=rng.integers(len(yy))
        u,v=int(xx[pos]),int(yy[pos])
        dist=(x-u)**2+(y-v)**2
        space&=dist>42**2
        mask=dist<=rad**2
        labels[mask]=i
        rgb[mask]+=sign*np.array([10.,25.,10.],'f')
        dots.append(dict(x=u,y=v,radius=rad,sign=sign))
    return dict(c,rgb=np.clip(rgb,0,255).astype('uint8')),labels,dots

def measure(c,inj,clean,after,f,labels,dots):
    green=c['rgb'][:,:,1].astype('f')
    observed=inj['rgb'][:,:,1].astype('f')-green
    drift=after[:,:,1]-clean[:,:,1]
    metrics={}
    for i,p in enumerate(dots,1):
        core=labels==i
        assert np.all(abs(observed[core])>0)
        key=str(p['radius'])+('_bright' if p['sign']>0 else '_dark')
        metrics[key]=float(np.sum(drift[core]*p['sign'])/np.sum(abs(observed[core])))
    return dict(copied=metrics,clean_mae=float(np.abs(clean-c['rgb'])[f].mean()),
        green_mae=float(np.abs(clean[:,:,1]-green)[f].mean()))

def baseline():
    threadpool_limits(limits=1)
    model=Background()
    start=time.monotonic()
    for i,r in enumerate(checks(),1):
        a,c=get_input(r)
        f=a['fov']
        inj,labels,dots=inject(c,f,r['sha256'])
        def one(analysis):
            return model.pair(analysis['rgb'],f,analysis['weights'],np.eye(3),False)[1:]
        clean,ok=one(c)
        after,ok2=one(inj)
        assert np.array_equal(ok,ok2) and ok[labels>0].all()
        result=measure(c,inj,clean,after,ok,labels,dots)
        lock(PROBE/(r['image_id']+'.json'),dict(dots=dots,baseline=result,script=sha(__file__),n=int(ok.sum())))
        if i%8==0:print('Normal checks',i,round(time.monotonic()-start,2))
if __name__=='__main__':baseline()
