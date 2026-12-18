"""Native-view normal patch PCA, enhanced features, and training-only low contrast examples."""
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'experiments62'))
from prepare import *
from threadpoolctl import threadpool_limits
threadpool_limits(1)
DATA=OUT/'data'
ROWS=get(H/'split.json')
VAR=['plain','D','B','C','BC','BD','CD','BCD']
def read_rgb(p):
    a=decode(p)[:,:,::-1].copy()
    h,w=a.shape[:2]
    return cv2.resize(a,(round(w*512/max(h,w)),round(h*512/max(h,w))),interpolation=cv2.INTER_AREA)
def grey(rgb):
    v=np.float32((rgb[:,:,0]>22)&(rgb[:,:,1]>9))
    return rgb[:,:,1].astype('f'),v
def resize(a,s):return cv2.resize(a,(s,s),interpolation=cv2.INTER_AREA)
def patches(g,v,s):
    valid=resize(v,s)
    im=resize(g*v,s)/np.maximum(.001,valid)
    a=cv2.blur(im*valid,(19,19))/np.maximum(.01,cv2.blur(valid,(19,19)))
    im=(im-a)*valid
    def cut(x):
        pad=np.pad(x,6,mode='reflect')
        return np.lib.stride_tricks.sliding_window_view(pad,(12,12))[::3,::3].reshape(-1,144)
    return cut(im),cut(valid)
def fit():
    rows=[r for r in get('lesion_extension/active_manifest_v2.json')['rows'] if r['role']=='normal_fit']
    assert {r['sha256'] for r in rows}=={r['sha'] for r in get('adaptive_pca_3/training.json')['fit']}
    assert len(rows)==124 and not set(r['sha256'] for r in rows)&set(r['digest'] for r in ROWS)
    def normal(r):
        assert sha(r['image_path'])==r['sha256'] and r['label']==0
        g,v=grey(read_rgb(r['image_path']))
        a,b=patches(g,v,128)
        x=a[b.min(1)>.98].astype('d')
        return x.T@x,len(x)
    with ThreadPoolExecutor(4) as pool:res=list(pool.map(normal,rows))
    cov=sum(t[0] for t in res)/sum(t[1] for t in res)
    l,e=np.linalg.eigh(cov)
    # Predict central 3x3 from a surrounding ring. Ridge penalty for weak directions.
    e=e[:,-16:]
    y,x=np.mgrid[:12,:12]
    ring=(np.maximum(abs(x-6),abs(y-6))>=3).ravel().astype(float)
    mid=(np.maximum(abs(x-6),abs(y-6))<=1).ravel()
    M=e.T*ring
    mat=(e[mid]@np.linalg.solve(M@e+np.diag(12/l[-16:]),M)).T
    print('normal patches',sum(t[1] for t in res))
    np.savez(OUT/'normal_pca.npz',matrix=mat.astype('f'),basis=e,eigenvalues=l,ring=ring,mid=mid)
def pca(g,v,s,mat):
    a,b=patches(g,v,s)
    side=s//3+1
    # Suppress low-support predictions near the FOV boundary.
    confidence=np.clip((b.mean(1)-.4)*2,0,1)
    pred=a@mat
    err=pred-a.reshape(-1,12,12)[:,5:8,5:8].reshape(-1,9)
    def back(x):
        u=x.reshape(side,side,3,3).transpose(0,2,1,3).reshape(side*3,side*3)[1:s+1,1:s+1]
        return cv2.resize(u,g.shape[::-1])
    return back(err*confidence[:,None]),back(np.repeat(confidence[:,None],9,axis=1))
def features63(rgb,mat):
    x,ok,box=features(rgb)
    g,v=grey(rgb)
    def rel(z,n):
        avg=cv2.blur(z*v,(n,n))/np.maximum(.01,cv2.blur(v,(n,n)))
        dev=cv2.blur((z-avg)**2*v,(n,n))/np.maximum(.01,cv2.blur(v,(n,n)))
        return (z-avg)/np.sqrt(9+dev)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    clahe=cv2.createCLAHE(2.5,(10,10)).apply(rgb[:,:,1]).astype('f')
    b=[rel(clahe,41)*37,rel(lab[:,:,1].astype('f'),59)*50,rel(np.log(g+5)*45,81)*40,rel(lab[:,:,0].astype('f'),23)*37]
    small,c=pca(g,v,128,mat)
    large,d=pca(g,v,65,mat)
    pc=[small*7,large*6,np.maximum(0,small+large)*3,(np.minimum(c,d)-.8)*90]
    extra=np.clip(np.stack(b+pc,axis=2)+128,0,255).astype('u1')
    extra[v==0]=128
    return np.concatenate([x,extra],2),ok,box
def canvas(rgb,mat):
    feat,valid,(x,y,w,h)=features63(rgb,mat)
    z=np.full((512,512,16),128,'u1')
    z[y:y+h,x:x+w]=feat
    return z
def build(r):
    key=r['key']
    f=DATA/(key+'.npy')
    meta=get(CACHE/(key+'.json'))
    x,y,w,h=meta['box']
    a=np.load(CACHE/(key+'.npy'))
    rgb=read_rgb(r['image'])
    z=canvas(rgb,MAT)
    assert np.array_equal(z[:,:,:8],a[:,:,:8])
    np.save(f,z[:,:,8:].copy())
    if r['role'] not in ('fit','TJ'):return {}
    # Store synthetic features separately. Only the training loader can select these.
    m=a[y:y+h,x:x+w,8:10].max(2).astype('f')/255
    g,v=grey(rgb)
    weight=v*(m<.05)
    den=cv2.blur(weight,(69,69))
    bg=cv2.blur(rgb.astype('f')*weight[:,:,None],(69,69))/np.maximum(.01,den[:,:,None])
    alpha=cv2.GaussianBlur(m,(0,0),1.6)*.58*(den>.21)
    # Preserve fine-scale texture, attenuate local shifts.
    smooth=cv2.GaussianBlur(rgb.astype('f'),(0,0),1.8)
    aug=np.clip(rgb.astype('f')+(bg-smooth)*alpha[:,:,None],0,255).astype('u1')
    np.save(DATA/(key+'_aug.npy'),canvas(aug,MAT))
    weak=[]
    for cx,cy in meta['large'][0]:
        u,t=cx-x,cy-y
        sl=np.s_[max(0,t-13):t+14,max(0,u-13):u+14]
        d=np.abs(g-bg[:,:,1])
        if np.any(m[sl]>.5) and np.median(d[sl][m[sl]>.5])<=12:weak.append([cx,cy])
    neg=(cv2.dilate(m,np.ones((31,31),'u1'))<.02)&(a[y:y+h,x:x+w,10]>0)
    contrast=(128-z[y:y+h,x:x+w,10].astype('f'))*neg
    sy,sx=np.where((contrast==cv2.dilate(contrast,np.ones((35,35),'u1')))&(contrast>36))
    hard=[[int(sx[i])+x,int(sy[i])+y] for i in np.argsort(-contrast[sy,sx])[:16]]
    return dict(weak=weak,negative=hard)
if __name__=='__main__':
    DATA.mkdir(exist_ok=True)
    fit()
    MAT=np.load(OUT/'normal_pca.npz')['matrix']
    start=time.time()
    with ThreadPoolExecutor(4) as pool:
        meta=[]
        for i,m in enumerate(pool.map(build,ROWS),1):
            meta.append(m)
            if not i%50:print(i,round(time.time()-start,1))
    dump(OUT/'features.json',dict(meta=meta,source=sha(__file__),pca=sha(OUT/'normal_pca.npz'),split=sha(H/'split.json')))
    print('weak',sum(len(x.get('weak',[])) for x in meta))

