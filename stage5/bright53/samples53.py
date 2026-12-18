"""Build EX+SE patch pools strictly from DDR fit images. Channel 9 in the old files is ignored."""
from pathlib import Path
import sys
D53=Path(__file__).resolve().parent
sys.path.insert(0,str(D53.parent/'filter52'))
from summary52 import *
C53=D53/'cache'
R53=D53/'results'
M53=D53/'model'
SEED53=531214
def samples53(r):
    rid=r['image_id']
    d=D53/'training'/rid
    sig=dict(image=r['sha256'],code=sha(__file__),source=sha(D44/'spots44.py'))
    if (d/'meta.json').exists():
        meta=get(d/'meta.json')
        assert meta['sig']==sig
        return meta
    src=D44/'cache'/rid
    assert r['role']=='fit' and get(src/'info.json')['source']==r['sha256']
    x=np.load(src/'x.npy')[:,:,:8]
    h,w=x.shape[:2]
    label=np.zeros((h,w),np.uint8)
    pts=[]
    for j,k in enumerate(['EX','SE']):
        path=r['annotations'][k]
        assert sha(path)==r['annotation_info'][k]['sha256']
        with Image.open(path) as im:m=np.float32(np.asarray(im.convert('L'))>0)
        mask=cv2.resize(m,(w,h),interpolation=cv2.INTER_AREA)>.15
        label[mask]|=1<<j
        _,_,stat,centroid=cv2.connectedComponentsWithStats(np.uint8(mask))
        loc=np.rint(centroid[1:,::-1]).astype(int)
        if j:pts.append(loc)
        else:
            tiny=stat[1:,4]<=51
            pts.extend([loc[tiny],loc[~tiny]])
    bright=128-x[:,:,3].astype('i2')
    peak=(bright>18)&(bright==cv2.dilate(bright,np.ones((17,17),np.uint8)))&(cv2.dilate(label,np.ones((25,25),np.uint8))==0)&(x[:,:,1]>35)
    p=np.argwhere(peak)
    pts.append(p[np.argsort(-bright[peak])[:700]])
    rng=np.random.default_rng(int(r['sha256'][:8],16)+SEED53)
    pts.append(np.column_stack([rng.integers(48,h-48,10),rng.integers(48,w-48,10)]))
    arrays=[]
    lengths=[]
    for i,(locations,count) in enumerate(zip(pts,[40,36,32,27,8])):
        if not len(locations):
            lengths.append(0)
            continue
        n=count if i>=3 else min(count,6*len(locations))
        lengths.append(n)
        idx=rng.choice(len(locations),n,replace=len(locations)<n)
        if i==3:idx[:9]=rng.integers(0,min(90,len(locations)),9)
        for y0,x0 in locations[idx]:
            y=max(0,min(h-96,y0-rng.integers(15,81)))
            u=max(0,min(w-96,x0-rng.integers(15,81)))
            arrays.append(np.dstack((x[y:y+96,u:u+96],label[y:y+96,u:u+96])))
    d.mkdir(parents=True,exist_ok=True)
    np.save(d/'patches.npy',np.stack(arrays))
    meta=dict(sig=sig,id=rid,pools=lengths,candidates=[len(v) for v in pts],patches=sha(d/'patches.npy'))
    save(d/'meta.json',meta)
    return meta
if __name__=='__main__':
    torch.set_num_threads(1)
    rows=sets44()[0]
    result=[]
    start=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for i,m in enumerate(pool.map(samples53,rows),1):
            result.append(m)
            if i==1 or i%30==0:print(i,round(time.monotonic()-start,1))
    lock(D53/'train.json',result)
    print('done',len(result),np.sum([z['pools'] for z in result],0))
