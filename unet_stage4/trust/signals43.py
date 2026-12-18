"""Keep the same three frozen experts across all trust switch combinations."""
from experts43 import *
import feedback42 as fb
import scoring42 as previous
from concurrent.futures import ThreadPoolExecutor
def masks(a,shape,info):
    w,h,l,b=info
    W,Y=shape
    M=a['matrix']@np.diag([W/w,Y/h,1.])
    out=np.zeros((960,960,3),np.uint8)
    for j,k in enumerate(['vessel_mask','repair_mask','fov']):
        out[b:b+h,l:l+w,j]=np.asarray(Image.fromarray(np.uint8(a[k])*255).transform((w,h),Image.Transform.AFFINE,tuple(M[:2].ravel()),resample=Image.Resampling.BILINEAR))
    return out
def get_inputs(r):
    rid=r['image_id']
    fit=r['role']=='fit'
    a,_,size=fb.fetch(r)
    info=resize_info(np.empty(size[::-1],np.uint8))
    if fit:
        d=A/'training'/rid
        e=FB/'training'/rid
        path=DATA/rid/'input.npy'
        assert sha(path)==get(path.parent/'stamp.json')['archive']
        x=np.load(path)[:,:,:5]
    else:
        d=A/'context'/rid
        e=FB/'context'/rid
        assert sha(r['image_path'])==r['sha256']
        with Image.open(r['image_path']) as im:x,_=features(np.array(im.convert('RGB')))
    src=d/'guided.npy'
    second=e/('guided.npy' if fit else 'both.npy')
    assert sha(src)==get(d/'stamp.json')['archive']
    assert sha(second)==get(e/'stamp.json')['files'][second.name]
    return np.concatenate([x,np.load(src),np.load(second),masks(a,size,info)],axis=2),a,info,size
def experts(raw_net,net,ctx,device):
    x=ctx[:,:,:5]
    vals=[images_to_scores(raw_net,x,device)]
    for j in [5,12]:
        vals.append(images_to_scores(net,np.concatenate([x,ctx[:,:,j:j+7]],axis=2),device))
    return np.stack(vals,-1)
def train_cases(r):
    d=T/'context'/r['image_id']
    d.mkdir(exist_ok=True,parents=True)
    path=d/'features.npy'
    sig=dict(source=r['sha256'],code=sha(__file__))
    if (d/'stamp.json').exists():
        assert get(d/'stamp.json')==dict(identity=sig,archive=sha(path))
        return
    ctx,a,info,shape=get_inputs(r)
    np.save(path,ctx)
    save(d/'stamp.json',dict(identity=sig,archive=sha(path)))
def prepare():
    fb.freeze()
    torch.set_num_threads(1)
    rows=partition()[0]
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(train_cases,rows),1):
            if i%50==0:print('Trust features',i,flush=True)
    lock(T/'features.json',dict(files={r['image_id']:get(T/'context'/r['image_id']/'stamp.json')['archive'] for r in rows},code=sha(__file__)))
    print('Features complete',len(rows))
def test_cases():
    fb.freeze()
    torch.set_num_threads(1)
    raw_net=fx.old.verified_net('fit_all','cuda')
    net=load(A)
    start=time.monotonic()
    for i,r in enumerate(fx.old.cohorts(),1):
        rid=r['image_id']
        d=T/'inputs'/rid
        d.mkdir(exist_ok=True,parents=True)
        sig=dict(source=r['sha256'],code=sha(__file__),prior=sha(FB/'design.json'))
        if (d/'stamp.json').exists():
            stamp=get(d/'stamp.json')
            assert stamp['identity']==sig and stamp['ctx']==sha(d/'context.npy') and stamp['score']==sha(d/'scores.npy')
            continue
        ctx,a,info,size=get_inputs(r)
        scores=experts(raw_net,net,ctx,'cuda')
        ref=[H/'inference'/rid/'fit_all.npy',A/'maps'/rid/'guided.npy',FB/'maps'/rid/'both.npy']
        err=[]
        for j,path in enumerate(ref):
            v=map_to_field(scores[:,:,j],info,size,a['matrix'],a['fov'])
            delta=float(np.max(abs(v-np.load(path))))
            err.append(delta)
            assert delta<1e-5 and np.array_equal(v>.7,np.load(path)>.7)
        np.save(d/'context.npy',ctx)
        np.save(d/'scores.npy',scores)
        save(d/'stamp.json',dict(identity=sig,info=list(info),shape=list(size),ctx=sha(d/'context.npy'),score=sha(d/'scores.npy'),error=err))
        if i%20==0 or i==1:print('Test inputs',i,round(time.monotonic()-start,1),flush=True)
    print('Ready',i)
if __name__=='__main__':
    if sys.argv[1]=='train':prepare()
    else:test_cases()
