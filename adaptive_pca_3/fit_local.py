"""Learn a masked conditional colour predictor at three physical scales.
No lesion data, center labels or test image values enter the fit.
"""
from inputs import *
import time
SCALES=(3,7,15)
N=1536
SEED=20261213
CENTER=slice(36,39)
OBS=np.ones(75,bool)
OBS[CENTER]=False
MODEL=OUT/'model'

def sample(a,c,rng,size):
    f=a['fov']
    valid=cv2.erode(f.astype('uint8'),np.ones((5*size,5*size),'uint8'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    y,x=np.nonzero(valid)
    if not len(y):raise ValueError('No valid training neighborhood')
    disc=np.flatnonzero((OD[valid]<60)|(FV[valid]<60))
    ids=np.r_[rng.choice(len(y),N*3//4),rng.choice(disc if len(disc) else len(y),N//4)]
    dy,dx=np.mgrid[-2:3,-2:3].reshape(2,-1)*size
    avg=cv2.blur(c['rgb'].astype('f'),(size,size))
    return avg[y[ids,None]+dy,x[ids,None]+dx].reshape(-1,75)

def conditional(cov):
    # Subspace observation model x = mean + U @ z + isotropic noise.
    eig,u=np.linalg.eigh(cov)
    eig,u=eig[::-1],u[:,::-1]
    rank=18
    noise=max(float(eig[rank:].mean()),1.)
    basis=u[:,:rank]*np.sqrt(np.maximum(eig[:rank]-noise,0))
    obs=basis[OBS]
    mapping=obs@np.linalg.solve(obs.T@obs+np.eye(rank)*noise,basis[CENTER].T)
    return mapping.astype('f'),u[:,:rank].astype('f'),eig,noise

def train():
    threadpool_limits(limits=1)
    rows=training()
    identity=dict(code=sha(__file__),training=sha(OUT/'training.json'),scales=list(SCALES),samples_per_scale=N*len(rows),rank=18)
    if (MODEL/'fit.json').exists():
        d=get(MODEL/'fit.json')
        assert d['identity']==identity and sha(MODEL/'local.npz')==d['weights']
        print('Existing fit verified')
        return
    MODEL.mkdir(exist_ok=True,parents=True)
    start=last=time.monotonic()
    sums={k:np.zeros(75) for k in SCALES}
    gram={k:np.zeros((75,75)) for k in SCALES}
    receipts={}
    for i,r in enumerate(rows,1):
        meta=TRAIN/r['image_id']/'metadata.json'
        while not meta.exists():
            if '--follow' not in sys.argv or time.monotonic()-last>300:raise FileNotFoundError(meta)
            time.sleep(2)
        a,c=get_input(r)
        receipts[r['image_id']]=sha(meta)
        rng=np.random.default_rng(SEED+i)
        for k in SCALES:
            X=sample(a,c,rng,k).astype('d')
            sums[k]+=X.sum(0)
            gram[k]+=X.T@X
        last=time.monotonic()
        if i==1 or i%20==0:print('Normal samples',i,round(last-start),flush=True)
    n=N*len(rows)
    params={}
    stats={}
    for k in SCALES:
        mu=sums[k]/n
        cov=(gram[k]-n*np.outer(mu,mu))/(n-1)
        w,u,v,noise=conditional(cov)
        params.update({f'mean{k}':mu.astype('f'),f'basis{k}':u,f'eigen{k}':v,f'kernel{k}':w})
        stats[k]=dict(retained=float(v[:18].sum()/v.sum()),noise=noise,channel_gain=w.reshape(24,3,3).sum(0).tolist())
    np.savez_compressed(MODEL/'local.npz',**params)
    save(MODEL/'fit.json',dict(identity=identity,inputs=receipts,weights=sha(MODEL/'local.npz'),stats=stats))
    print('Fit complete',n,'per scale',stats)
if __name__=='__main__':train()
