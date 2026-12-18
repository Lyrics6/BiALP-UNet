"""Separate training banks. HE and bright borders use context. MA uses native details."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'grow54'))
from limit54 import *
import random,copy
D55=Path(__file__).resolve().parent
C55=D55/'cache'
R55=D55/'results'
N55=D55/'models'
P55=D55/'patches'
for path55 in (C55,R55,N55,P55):path55.mkdir(exist_ok=True,parents=True)
def context55(x):
    h,w=x.shape[:2]
    z=np.dstack([cv2.resize(x[:,:,j:j+4].copy(),(w//2,h//2),interpolation=cv2.INTER_AREA) for j in (0,4)])
    for j,channel,n,gain in [(3,1,17,6),(4,1,65,4),(7,0,45,5)]:
        v=z[:,:,channel].copy()
        z[:,:,j]=np.clip((v.astype('i2')-cv2.blur(v,(n,n)))*gain+128,0,255).astype('uint8')
    return z
def sample55(r):
    rid=r['image_id']
    assert r['role']=='fit'
    stamp=P55/(rid+'.json')
    labels={}
    sig=dict(source=r['sha256'],code=sha(__file__),labels={})
    for k in TYPES:
        path=r['annotations'][k]
        sig['labels'][k]=sha(path)
        assert sig['labels'][k]==r['annotation_info'][k]['sha256']
    if stamp.exists():
        meta=get(stamp)
        if meta['sig']==sig:return meta
    assert sha(r['image_path'])==r['sha256']
    for k in TYPES:
        with Image.open(r['annotations'][k]) as im:labels[k]=np.uint8(np.asarray(im.convert('L'))>0)
    raw=rgb531(r['image_path'])
    assert all(m.shape==raw.shape[:2] for m in labels.values())
    meta=dict(id=rid,sig=sig)
    rng=np.random.default_rng(int(r['sha256'][:8],16)+5514)
    def centers(mask):
        n,ids,st,p=cv2.connectedComponentsWithStats(mask)
        return p[1:,::-1].round().astype(int),st[1:,4]
    def build(name,x,y,groups,limits,side):
        h,w=x.shape[:2]
        patches=[];counts=[]
        for group,limit in zip(groups,limits,strict=True):
            count=min(len(group)*5,limit)
            counts.append(count)
            if not count:continue
            for j in rng.choice(len(group),size=count,replace=count>len(group)):
                cy,cx=group[j]
                v=int(np.clip(cy-rng.integers(side//4,side*3//4),0,h-side))
                u=int(np.clip(cx-rng.integers(side//4,side*3//4),0,w-side))
                patches.append(np.dstack([x[v:v+side,u:u+side],y[v:v+side,u:u+side]]))
        dst=P55/(rid+'_'+name+'.npy')
        np.save(dst,np.stack(patches))
        meta[name]=dict(counts=counts,digest=sha(dst))
    def rand(h,w):return rng.integers([0,0],[h,w],size=(16,2))
    def hard(v,mask,valid):
        peak=(v==cv2.dilate(v,np.ones((13,13),np.uint8)))&(v>139)&valid&(cv2.dilate(mask,np.ones((15,15),np.uint8))==0)
        p=np.argwhere(peak)
        return p[np.argsort(-v[peak].astype(int))[:500]]
    dark=D44/'cache'/rid
    assert get(dark/'info.json')['source']==r['sha256']
    x=context55(np.load(dark/'x.npy',mmap_mode='r'))
    h,w=x.shape[:2]
    def resize(m):return np.uint8(cv2.resize(m.astype('f'),(w,h),interpolation=cv2.INTER_AREA)>.24)
    he,ex,se=[resize(labels[k]) for k in ['HE','EX','SE']]
    bright=ex|se
    edge=cv2.morphologyEx(bright,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    hp,area=centers(he)
    bpts=np.argwhere(edge)
    build('context',x,255*np.dstack([he,bright,edge]),[hp[area>=40],hp[area<40],np.argwhere(he),bpts,np.argwhere(se),hard(x[:,:,4],he,x[:,:,1]>38),rand(h,w)],[18,14,12,20,9,17,6],128)
    # Full resolution without interpolating the tiny target mask.
    ma=labels['MA']
    p,area=centers(ma)
    heat=np.zeros_like(ma)
    h,w=ma.shape
    sigma=np.clip(max(h,w)/1800,1.,3.)
    for cy,cx in p:
        yy=slice(max(0,cy-9),min(h,cy+10));xx=slice(max(0,cx-9),min(w,cx+10))
        gy,gx=np.ogrid[yy,xx]
        tile=heat[yy,xx]
        np.maximum(tile,np.uint8(255*np.exp(-((gy-cy)**2+(gx-cx)**2)/(2*sigma*sigma))),out=tile)
    u=inputs531(raw)
    score=255-u[:,:,4]
    small=2*np.sqrt(area/np.pi)*960/max(h,w)<=3
    build('micro',u,np.dstack([ma*255,heat,(ma|labels['HE'])*255]),[p[small],p[~small],hard(score,ma,raw[:,:,1]>30),np.argwhere(labels['HE']),rand(h,w)],[38,22,28,9,6],96)
    save(stamp,meta)
    return meta
if __name__=='__main__':
    torch.set_num_threads(1)
    rows=sets44()[0]
    assert len(rows)==299 and [r['image_id'] for r in rows]==[m['id'] for m in get(ROOT/'train.json')]
    bank=[];start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,m in enumerate(pool.map(sample55,rows),1):
            bank.append(m)
            if i%40==0 or i==1:print(i,round(time.monotonic()-start,1))
    lock(D55/'train.json',bank)
    for name in ['context','micro']:print(name,np.sum([r[name]['counts'] for r in bank],0))
