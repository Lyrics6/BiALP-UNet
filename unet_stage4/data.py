"""Audit photos before using annotations. Train at higher resolution than the PCA grid."""
from acquire import *
import cv2,numpy as np
from PIL import Image
from collections import Counter
cv2.setNumThreads(1)
SIDE=960
DATA=H/'patches'
def resize_info(rgb):
    h,w=rgb.shape[:2]
    ratio=SIDE/max(h,w)
    W,H0=round(w*ratio),round(h*ratio)
    return W,H0,(SIDE-W)//2,(SIDE-H0)//2
def features(rgb):
    w,h,x,y=resize_info(rgb)
    img=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
    f=(img.max(2)>20).astype('f')
    rgb=img.astype('f')
    inside=cv2.erode(f,np.ones((15,15),'uint8'))>0
    if inside.sum()<500:raise ValueError('Insufficient field')
    med=np.median(rgb[inside][::4],axis=0)
    scale=np.maximum(np.std(rgb[inside][::4],axis=0),[18,10,8]).astype('f')
    z=(rgb-med)*np.array([37,36,30],'f')/scale
    g=rgb[:,:,1]
    channels=[]
    for k in (5,23):
        def smooth(a):
            t=cv2.resize(a,(w//2,h//2),interpolation=cv2.INTER_AREA)
            return cv2.resize(cv2.GaussianBlur(t,(0,0),k*.5),(w,h))
        diff=g-smooth(g*f)/np.maximum(smooth(f),.001)
        gain=np.clip(24/max(float(np.std(diff[inside])),1),1.6,6)
        channels.append(diff*gain)
    output=np.zeros((SIDE,SIDE,5),np.uint8)
    data=np.uint8(np.clip(np.dstack([z,*channels])+128,0,255))
    data[f==0]=0
    output[y:y+h,x:x+w]=data
    return output,(w,h,x,y)
def extract(r):
    path=Path(r['image_path'])
    assert sha(path)==r['sha256']
    with Image.open(path) as f:rgb=np.array(f.convert('RGB'))
    x,(w,h,dx,dy)=features(rgb)
    t=np.zeros((SIDE,SIDE),'uint8')
    for i,code in enumerate(CODES):
        p=r['annotations'][code]
        assert sha(p)==r['annotation_info'][code]['sha256']
        with Image.open(p) as f:m=np.asarray(f.convert('L'))
        assert m.shape==rgb.shape[:2] and np.isin(m,[0,1,255]).all()
        # Preserve subpixel dark lesions under downsampling.
        small=cv2.resize((m>0).astype('f'),(w,h),interpolation=cv2.INTER_AREA)
        t[dy:dy+h,dx:dx+w]|=(small>.15).astype('uint8')<<i
    t[~x.any(2)]=0
    folder=DATA/r['image_id']
    folder.mkdir(exist_ok=True,parents=True)
    ar=folder/'input.npy'
    np.save(ar,np.dstack((x,t)))
    record=dict(code=sha(__file__),source=r['sha256'],archive=sha(ar),pixels=[int(np.count_nonzero(t&(1<<i))) for i in range(4)])
    save(folder/'stamp.json',record)
    return record
def stage():
    sys.path.insert(0,str(DD))
    import build_protocol as check
    prior=get(DD/'prior_photo_fingerprints.json')
    prev=get(DD/'protocol.json')['rows']
    prior+=[check.fingerprint(Path(r['image_path'])) for r in prev]
    oldbits=np.array([[c=='1' for c in r['phash'][0]] for r in prior],bool)
    known={r['sha256'] for r in prior}
    groups={r['filename_group'] for r in prev}
    cfg,files=plan()
    keep=[];audit=[];fpnew=[]
    deadline=time.monotonic()+1200
    def complete(r):
        paths=[H/'data'/s for s in r['paths']]
        return all(p.is_file() for p in paths)
    futures=[]
    with ThreadPoolExecutor(3) as pool:
        for j,r in enumerate(cfg['rows']):
            while not complete(r):
                if time.monotonic()>deadline:raise TimeoutError(r['id'])
                time.sleep(2)
            paths=[H/'data'/s for s in r['paths']]
            for p,key in zip(paths,r['paths']):
                entry=files[key]
                assert p.stat().st_size==entry['size']
                if 'lfs' in entry:assert sha(p)==entry['lfs']['oid']
                else:
                    b=p.read_bytes()
                    assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()==entry['oid']
            fp=check.fingerprint(paths[0])
            bits=np.array([[c=='1' for c in h] for h in fp['phash']],bool)
            dist=np.min(np.count_nonzero(oldbits[:,None,:]!=bits[None,:,:],axis=2),axis=1)
            suspects=[prior[k] for k in np.flatnonzero(dist<=6)]
            suspects+=[old for old in fpnew if min(sum(a!=b for a,b in zip(u,v)) for u in old['phash'] for v in fp['phash'])<=6]
            checks=[(z['path'],check.texture_similarity(paths[0],z['path'])) for z in suspects]
            skip=(r['group'] in groups or fp['sha256'] in known or any(v>=.85 for p,v in checks))
            audit.append(dict(id=r['id'],excluded=skip,matches=checks))
            if skip:print('Excluded',r['id']);continue
            groups.add(r['group']);known.add(fp['sha256']);fpnew.append(fp)
            item=dict(image_id=r['id'],role=r['role'],image_path=str(paths[0]),sha256=fp['sha256'],filename_group=r['group'],
                annotations={k:str(p) for k,p in zip(CODES,paths[1:])},
                annotation_info={k:dict(sha256=sha(p)) for k,p in zip(CODES,paths[1:])})
            keep.append(item)
            if item['role']=='fit':
                folder=DATA/item['image_id']
                if (folder/'stamp.json').exists():
                    m=get(folder/'stamp.json')
                    assert m['source']==item['sha256'] and m['code']==sha(__file__) and m['archive']==sha(folder/'input.npy')
                else:futures.append(pool.submit(extract,item))
                for future in futures:
                    if future.done() and future.exception():future.result()
            fit=[z for z in keep if z['role']=='fit']
            if len(fit)==80 and item['role']=='fit':
                for task in futures:task.result()
                lock(H/'fit80.json',dict(rows=fit,source=sha(__file__)))
                print('Ready 80',flush=True)
            if (j+1)%30==0:print('Screened',j+1,len(keep),flush=True)
        for task in futures:task.result()
    assert len(fit)>=80
    lock(H/'fit_all.json',dict(rows=fit,source=sha(__file__)))
    lock(H/'protocol.json',dict(rows=keep,prior=len(prior),audit=audit,original=sha(DD/'protocol.json'),counts=dict(Counter(r['role'] for r in keep))))
    print('Completed',Counter(r['role'] for r in keep))
if __name__=='__main__':stage()
