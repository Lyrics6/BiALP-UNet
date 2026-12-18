"""Native-resolution patches. Fit images only, labels isolated from inference."""
from pathlib import Path
import sys,random,copy
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'bright53'))
from trial53 import *
ROOT=Path(__file__).resolve().parent
TR=ROOT/'training'
NET=ROOT/'model'
CACHE=ROOT/'cache'
OUT=ROOT/'results'
for folder in (TR,NET,CACHE,OUT):folder.mkdir(exist_ok=True,parents=True)
def rgb531(path):
    with Image.open(path) as im:return np.asarray(im.convert('RGB'))
def inputs531(rgb):
    r,g,b=cv2.split(rgb)
    detail=[]
    for plane,n,gain in [(g,7,9),(g,19,6),(g,45,4),(r,19,6),(b,19,6)]:
        detail.append(np.clip((plane.astype('i2')-cv2.blur(plane,(n,n)))*gain+128,0,255).astype('uint8'))
    return np.dstack([rgb,*detail])
def prepare531(r):
    rid=r['image_id']
    assert r['role']=='fit'
    dest=TR/(rid+'.npy')
    record=dest.with_suffix('.json')
    assert sha(r['image_path'])==r['sha256']
    path=r['annotations']['EX']
    sig=dict(image=r['sha256'],code=sha(__file__),EX=sha(path))
    assert sig['EX']==r['annotation_info']['EX']['sha256']
    if record.exists():
        meta=get(record)
        assert meta['sig']==sig and meta['patches']==sha(dest)
        return meta
    rgb=rgb531(r['image_path'])
    h,w=rgb.shape[:2]
    with Image.open(path) as im:mask=np.uint8(np.asarray(im.convert('L'))>0)
    assert mask.shape==(h,w)
    n,ids,stat,centers=cv2.connectedComponentsWithStats(mask)
    scale=max(h,w)/960
    diam=2*np.sqrt(stat[:,4]/np.pi)/scale
    tiny=(diam<=3)&(np.arange(n)>0)
    small=(diam<=6)&(np.arange(n)>0)
    heat=np.zeros_like(mask)
    for j in np.flatnonzero(tiny):
        u,y=np.rint(centers[j]).astype(int)
        sigma=max(1.,min(4.,scale*.6))
        rad=int(np.ceil(sigma*3))
        y0,y1=max(0,y-rad),min(h,y+rad+1)
        x0,x1=max(0,u-rad),min(w,u+rad+1)
        gy,gx=np.ogrid[y0:y1,x0:x1]
        a=heat[y0:y1,x0:x1]
        np.maximum(a,np.uint8(255*np.exp(-((gx-u)**2+(gy-y)**2)/(2*sigma**2))),out=a)
    labels=np.dstack([np.uint8(tiny[ids])*255,heat,np.uint8(small[ids])*255])
    del ids
    x=inputs531(rgb)
    signal=x[:,:,4].copy()
    peak=(signal>=149)&(signal==cv2.dilate(signal,np.ones((15,15),np.uint8)))&(cv2.dilate(mask,np.ones((19,19),np.uint8))==0)&(x[:,:,1]>40)
    rng=np.random.default_rng(int(r['sha256'][:8],16)+531)
    neg=np.argwhere(peak)
    neg=neg[np.argsort(-signal[peak].astype(int))[:600]]
    pools=[centers[tiny,::-1],centers[small&~tiny,::-1],centers[(~small)&(np.arange(n)>0),::-1],neg,
        np.column_stack([rng.integers(48,h-48,10),rng.integers(48,w-48,10)])]
    patches=[]; counts=[]
    for i,(p,limit) in enumerate(zip(pools,[64,24,10,32,8])):
        amount=min(len(p)*6,limit)
        counts.append(amount)
        if not amount:continue
        ix=rng.choice(len(p),size=amount,replace=amount>len(p))
        for y,u in p[ix]:
            y=int(np.clip(round(y)-rng.integers(22,75),0,h-96))
            u=int(np.clip(round(u)-rng.integers(22,75),0,w-96))
            patches.append(np.dstack([x[y:y+96,u:u+96],labels[y:y+96,u:u+96]]))
    np.save(dest,np.stack(patches))
    meta=dict(id=rid,sig=sig,patches=sha(dest),tiny=int(tiny.sum()),counts=counts)
    save(record,meta)
    return meta
if __name__=='__main__':
    torch.set_num_threads(1)
    start=time.monotonic()
    rows=sets44()[0]
    assert [r['image_id'] for r in rows]==[q['id'] for q in get(D53/'train.json')] and len(rows)==299
    done=[]
    with ThreadPoolExecutor(3) as pool:
        for i,q in enumerate(pool.map(prepare531,rows),1):
            done.append(q)
            if i%40==0 or i==1:print(i,round(time.monotonic()-start,1))
    lock(ROOT/'train.json',done)
    print('done',sum(r['tiny'] for r in done),np.sum([r['counts'] for r in done],0))
