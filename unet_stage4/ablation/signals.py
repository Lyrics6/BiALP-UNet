"""Generate frozen PCA context without reading segmentation labels."""
from learn import *
import infer as old, evaluate as prior, pca_bridge as bridge
sys.path.insert(0,str(H.parent/'adaptive_pca_3/refine'))
import detector as dt
from concurrent.futures import ProcessPoolExecutor

def init():
    global renderer,model,params
    bridge.threadpool_limits(1)
    torch.set_num_threads(1)
    renderer=bridge.Renderer(threads=3)
    model=dt.ExposedPCA()
    params=bridge.settings()

def make(a,c,shape,global_rgb=None,dark=True):
    z=model.predict(a,c,global_rgb)
    f=a['fov']
    raw=dict(base=z['raw']['detail'][f])
    if dark:raw['dark']=dt.compact_dark(a,c,z)[f]
    s=dt.scale_signals(raw,f,*params)
    ratio=np.zeros(f.shape,'f')
    ratio[f]=s['base']
    bg=z['background']
    enc=np.dstack(((bg-np.array([220,115,65],'f'))*np.array([1.,1.7,2.6],'f'),(c['rgb']-bg)*4,(ratio-.35)*80))
    assert np.isfinite(enc).all()
    enc[~z['valid']]=0
    enc=np.uint8(np.clip(enc+128,0,255))
    W,Y=shape
    w,h,x,y=resize_info(np.empty((Y,W),np.uint8))
    m=a['matrix']@np.diag([W/w,Y/h,1.])
    out=np.full((SIDE,SIDE,7),128,np.uint8)
    for j in range(7):
        t=Image.fromarray(enc[:,:,j]).transform((w,h),Image.Transform.AFFINE,tuple(m[:2].ravel()),
          resample=Image.Resampling.BILINEAR,fillcolor=128)
        out[y:y+h,x:x+w,j]=np.asarray(t)
    return s,out

def run(r):
    fit=r['role']=='fit'
    rid=r['image_id']
    dest=ROOT/('training' if fit else 'context')/rid
    dest.mkdir(exist_ok=True,parents=True)
    sig=dict(source=r['sha256'],code=sha(__file__))
    if (dest/'stamp.json').exists():
        stamp=get(dest/'stamp.json')
        assert stamp['identity']==sig and stamp['archive']==sha(dest/'guided.npy')
        if not fit:assert stamp['dark']==sha(dest/'dark.npy')
        return stamp
    assert sha(r['image_path'])==r['sha256']
    glob=None
    with Image.open(r['image_path']) as im:
        shape=im.size
        if fit or r['role']=='fresh':
            d=get(dest/'decision.json' if fit else H/'fresh'/rid/'stamp.json')['decision']
            a=renderer.process(im.convert('RGB'),d)
            c=bridge.aligned_quality(a,d,bridge.REF)
        else:
            a,c=dt.get_input(r)
            glob=dt.cached(r,a['fov'])
    s,out=make(a,c,shape,glob,not fit)
    result=dict(identity=sig)
    if not fit:
        with np.load(H/'inference'/rid/'reference.npz') as ref:
            assert all(np.array_equal(a[k],ref[k]) for k in ['matrix','fov']),rid
            result['err']=float(abs(s['base']-ref['pca']).max())
            assert result['err']<.0001,(rid,result)
        if r['role']!='fresh':
            archived=dt.fetch(r)
            assert np.array_equal(archived['dark'],s['dark'])
        v=np.sqrt(np.minimum(1.3,s['dark'])*np.minimum(s['base'],1.))
        assert np.isfinite(v).all()
        np.save(dest/'dark.npy',v)
        result['dark']=sha(dest/'dark.npy')
    np.save(dest/'guided.npy',out)
    result['archive']=sha(dest/'guided.npy')
    save(dest/'stamp.json',result)
    return result

def main():
    assert bridge.verify_model()=='detail'
    fit=get(H/'fit_all.json')['rows']
    ev=old.cohorts()
    start=time.monotonic()
    def pending():
        for r in ev:yield r
        for r in fit:
            while not (ROOT/'training'/r['image_id']/'decision.json').exists():
                if time.monotonic()-start>3600:raise TimeoutError(r['image_id'])
                time.sleep(.5)
            yield r
    from collections import deque
    todo=deque()
    n=0
    def check():
        nonlocal n
        r,j=todo.popleft()
        rec=j.result()
        n+=1
        if n%20==0 or n in [1,153,196,197,495]:print('Ready',n,r['image_id'],round(time.monotonic()-start,1),rec.get('err'),flush=True)
    with ProcessPoolExecutor(5,initializer=init) as pool:
        for r in pending():
            todo.append((r,pool.submit(run,r)))
            if len(todo)>=15:check()
        while todo:check()
    lock(ROOT/'train_features.json',dict(archives={r['image_id']:get(ROOT/'training'/r['image_id']/'stamp.json')['archive'] for r in fit},code=sha(__file__),pca=sha(dt.MODEL/'selection.json')))
if __name__=='__main__':main()
