"""Separate frozen global and local residuals, raw network, dark network and guided control."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dark'))
from score44 import *
from itertools import combinations
D45=Path(__file__).resolve().parent
R45=D45/'results'
C45=D45/'cache'
KEYS45=[''.join(p) for n in range(1,5) for p in combinations('GLUD',n)]+['ED','GLED']
BLOCKS='GLUDE'
def pca45(c,z,f,k):
    good=z[k+'_ok']
    bg=z['global_rgb' if k=='global' else 'local']
    rgb=c['rgb'].astype('f')
    r,g,b=cv2.split((rgb-bg)*good[:,:,None])
    def smooth(t,n):
        return cv2.blur(t,(n,n))/np.maximum(.05,cv2.blur(good.astype('f'),(n,n)))
    near=smooth(g,5)
    far=smooth(g,17)
    evidence=cv2.blur(np.abs(g),(7,7))
    return np.stack([r/24,g/20,b/18,near/18,far/16,(g-near)/10,evidence/16,good.astype('f')],axis=2)[f]
def response45(v,f):
    grid=np.zeros(f.shape,'f')
    grid[f]=v
    def blur(n):return cv2.blur(grid,(n,n))[f]
    def peak(n):return cv2.dilate(grid,np.ones((n,n),np.uint8))[f]
    return np.stack([v,v*v,blur(3),blur(9),blur(31),peak(3),peak(13),peak(51)],1)*1.5
def build45(a,c,z,raw,dark,guided):
    f=a['fov']
    parts=[pca45(c,z,f,k) for k in ['global','local']]+[response45(v,f) for v in (raw,dark,guided)]
    x=np.clip(np.stack(parts,1),-5,5).astype('float16')
    assert x.shape==(int(f.sum()),5,8) and np.isfinite(x).all()
    return x
def frozen45(rid):
    with np.load(T/'maps'/rid/'late.npz') as z:guided=z['ABC']
    with np.load(D44/'cache'/rid/'field.npz') as z:dark=z['soft']
    return np.load(H/'inference'/rid/'fit_all.npy'),dark,guided
def prep45(r):
    rid=r['image_id']
    d=C45/rid
    sig=dict(image=r['sha256'],code=sha(__file__),d44=sha(D44/'cache'/rid/'pred.json'),t43=sha(T/'maps'/rid/'late.json'))
    if (d/'stamp.json').exists():
        meta=get(d/'stamp.json')
        assert meta['sig']==sig and meta['array']==sha(d/'x.npy')
        return meta
    a,c,shape=fb.fetch(r)
    f=a['fov']
    ref=field44(rid)
    assert np.array_equal(f,ref['fov']) and np.array_equal(a['matrix'],ref['matrix'])
    glob=None if r['role']=='fresh' else fb.sg.dt.cached(r,f)
    z=fb.pca.predict(a,c,glob)
    raw,dark,guided=frozen45(rid)
    with np.load(T/'maps'/rid/'early.npz') as v:assert np.array_equal(v['raw'],raw)
    x=build45(a,c,z,raw,dark,guided)
    d.mkdir(parents=True,exist_ok=True)
    np.save(d/'x.npy',x)
    meta=dict(id=rid,sig=sig,global_fraction=float(z['global_ok'][f].mean()),local_fraction=float(z['local_ok'][f].mean()),array=sha(d/'x.npy'))
    save(d/'stamp.json',meta)
    return meta
def ordered45():
    return sorted(sets44()[1],key=lambda r:r['role']!='lesion_dev')
if __name__=='__main__':
    fb.init()
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        items=[]
        for i,item in enumerate(pool.map(prep45,ordered45()),1):
            items.append(item)
            if i==1 or i%20==0:print(i,item['id'],round(time.monotonic()-start,1))
            if i==80:lock(D45/'development.json',items)
    lock(D45/'inputs.json',items)
    print('Done',len(items))
