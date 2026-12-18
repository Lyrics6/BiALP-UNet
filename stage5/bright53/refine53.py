"""Exploratory pixel verifier. Generate exactly the same descriptors on both grids."""
from summary53 import *
V53=D53/'verifier'
def desc53(t,g,a,feats,x,shape):
    # Only look at new candidates and include weaker neural peaks supported by top hat.
    ix=np.flatnonzero((t['B']>=.55)|((t['A']>=.14)&(t['B']>=.1))|(t['A']>=.26))
    idx=t['idx'][ix]
    f=a['fov']
    wh=shape if g=='native' else f.shape[::-1]
    W,H0=shape
    y,u=np.unravel_index(idx,wh[::-1])
    if g=='native':
        K=warp51(np.arange(f.size,dtype='i').reshape(f.shape),shape,a)
        xy=K.ravel()[idx]
        del K
        px,py=(u+.5)/W,(y+.5)/H0
    else:
        xy=idx
        M=np.linalg.inv(a['matrix'])
        px=(M[0,0]*(u+.5)+M[0,1]*(y+.5)+M[0,2])/W
        py=(M[1,0]*(u+.5)+M[1,1]*(y+.5)+M[1,2])/H0
    src=np.full(f.size,-1,dtype='i')
    src[f.ravel()]=np.arange(int(f.sum()))
    assert np.all(src[xy]>=0)
    h,w=x.shape[:2]
    yy=np.clip((py*h).astype('i'),0,h-1)
    xx=np.clip((px*w).astype('i'),0,w-1)
    raw=x[yy,xx].astype('f')
    def stat(v,r):
        return cv2.blur(v,(r,r))[yy,xx].astype('f')
    green=x[:,:,1].copy()
    blue=x[:,:,2].copy()
    red=x[:,:,0].copy()
    excess=raw[:,1]-stat(green,15)
    add=[excess,excess-(raw[:,0]-stat(red,15)),excess-(raw[:,2]-stat(blue,15)),raw[:,1]-stat(green,45),
         stat(green,91),np.clip(fb.sg.dt.FV.ravel()[xy],0,110),np.clip(fb.sg.dt.OD.ravel()[xy],0,100)]
    # Context on both sides of 5.2 boundaries comes from the continuous frozen inputs.
    first=np.stack([t[k][ix] for k in 'ABCD']+add,1)
    out=np.concatenate([first,raw,feats[src[xy]].reshape(len(idx),40)],1).astype('float16')
    assert np.isfinite(out).all()
    return idx,out
def prep53(r):
    rid=r['image_id']
    d=C53/rid
    meta=d/'details.json'
    sig=dict(code=sha(__file__),input=sha(d/'ready.json'))
    if meta.exists():
        assert get(meta)['sig']==sig
        return
    x=np.load(D44/'cache'/rid/'x.npy')
    a=field44(rid)
    features=features45(rid)
    shape=tuple(get(D44/'cache'/rid/'info.json')['shape'])
    m=dict(sig=sig)
    for g in GRIDS:
        with np.load(d/(g+'.npz')) as z:t=dict(z)
        idx,mat=desc53(t,g,a,features,x,shape)
        path=d/(g+'_detail.npz')
        np.savez(path,idx=idx,x=mat)
        m[g]=sha(path)
    save(meta,m)
if __name__=='__main__':
    torch.set_num_threads(1)
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(prep53,ordered45()),1):
            if i%20==0 or i==1:print(i,round(time.monotonic()-start,1))
    print('done')
