"""Dark, approximately compact responses. No image annotations enter inputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'trust'))
from measure43 import *
import measure43 as prev
from concurrent.futures import ThreadPoolExecutor
D44=Path(__file__).resolve().parent
R44=D44/'results'
SIDE=2560
cv2.setNumThreads(1)
def inputs(path,a):
    with Image.open(path) as im:
        W,Y=im.size
        w,h=[round(t*SIDE/max(W,Y)) for t in (W,Y)]
        rgb=cv2.resize(np.asarray(im.convert('RGB')),(w,h),interpolation=cv2.INTER_AREA if W>w else cv2.INTER_LINEAR)
    v,s,f=masks44(a,(W,Y),(w,h))
    green=rgb[:,:,1].copy()
    valid=(cv2.erode(f,np.ones((27,27),np.uint8))>190)&(green>9)
    g=cv2.GaussianBlur(green,(5,5),.9).astype('f')
    def ring(source,r):
        padded=cv2.copyMakeBorder(source,r,r,r,r,cv2.BORDER_REFLECT)
        def delta(y,x):return padded[r+y:r+y+h,r+x:r+x+w]-source
        d=round(r*.7071)
        pairs=[np.minimum(delta(y,x),delta(-y,-x)) for y,x in [(0,r),(r,0),(d,d),(d,-d)]]
        return .6*np.minimum.reduce(pairs)+.1*sum(pairs)
    # Suppress elongated valleys using contrast on opposing sides.
    score=np.maximum(ring(g,5),ring(cv2.blur(g,(5,5)),10))
    score=np.maximum(score,0)*(1-.55*v.astype('f')/255)*valid
    detail=cv2.blur(g,(25,25))-g
    wide=cv2.blur(g,(71,71))-g
    x=np.dstack([rgb,np.clip(128+6*detail,0,255).astype('uint8'),np.clip(128+4*wide,0,255).astype('uint8'),v,s,
                 np.clip(128+6*(cv2.blur(rgb[:,:,0].astype('f'),(31,31))-rgb[:,:,0]),0,255).astype('uint8')])
    return x,score,valid
def masks44(a,shape,size):
    w,h=size
    M=a['matrix']@np.diag([shape[0]/w,shape[1]/h,1.])
    return [np.asarray(Image.fromarray(np.uint8(a[k])*255).transform(size,Image.Transform.AFFINE,tuple(M[:2].ravel()),resample=Image.Resampling.BILINEAR)) for k in ('vessel_mask','repair_mask','fov')]
def prepare(r):
    rid=r['image_id']
    d=D44/'cache'/rid
    if (d/'info.json').exists():
        return get(d/'info.json')
    a,_,shape=fb.fetch(r)
    assert sha(r['image_path'])==r['sha256']
    x,score,valid=inputs(r['image_path'],a)
    h,w=valid.shape
    d.mkdir(parents=True,exist_ok=True)
    meta=dict(id=rid,shape=list(shape),source=r['sha256'],code=sha(__file__))
    if r['role']=='fit':
        bits=np.zeros((h,w),np.uint8)
        pools=[]
        for j,k in enumerate(['MA','HE']):
            p=r['annotations'][k]
            assert sha(p)==r['annotation_info'][k]['sha256']
            with Image.open(p) as im:raw=np.uint8(np.asarray(im.convert('L'))>0)
            m=cv2.resize(raw.astype('f'),(w,h),interpolation=cv2.INTER_AREA)>.15
            bits[m]|=1<<j
            n,labels,stats,centers=cv2.connectedComponentsWithStats(np.uint8(m))
            pts=centers[1:,::-1].round().astype(int)
            if not j:
                small=stats[1:,4]<=51
                pools.extend([pts[small],pts[~small]])
            else:pools.append(pts)
        maxima=(score>=cv2.dilate(score,np.ones((15,15),np.uint8)))&(score>1)&(cv2.dilate(bits,np.ones((17,17),np.uint8))==0)
        pts=np.argwhere(maxima)
        pools.append(pts[np.argsort(-score[maxima])[:500]])
        meta['pools']=[len(p) for p in pools]
        np.savez(d/'points.npz',**{str(i):p for i,p in enumerate(pools)})
        x=np.dstack([x,bits])
    else:
        np.save(d/'score.npy',np.where(valid,np.clip(score*4,0,254),255).astype('uint8'))
    np.save(d/'x.npy',x)
    save(d/'info.json',meta)
    return meta
def sets44():
    train=get(H/'fit_all.json')['rows']
    test=fx.old.cohorts()
    assert len(train)==299 and len(test)==196
    assert len({r['sha256'] for r in train+test})==495
    return train,test
if __name__=='__main__':
    start=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for name,rows in zip(['train','eval'],sets44()):
            info=[]
            for i,m in enumerate(pool.map(prepare,rows),1):
                assert m['code']==sha(__file__) and m['source']==rows[i-1]['sha256']
                info.append(m)
                if i%25==0 or i==1:print(name,i,round(time.monotonic()-start,1),m.get('pools'))
            lock(D44/(name+'_manifest.json'),info)
            print(name,'done',len(info))
