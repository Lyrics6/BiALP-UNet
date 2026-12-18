"""Apply trust controls on the 960 grid, then use the original affine evaluation grid."""
from gate43 import *
from concurrent.futures import ThreadPoolExecutor
EARLY=['base','feedback','A','B','AB','average','raw']
LATE=['C','AC','BC','ABC']
def readcase(r):
    d=T/'inputs'/r['image_id']
    m=get(d/'stamp.json')
    assert m['identity']==dict(source=r['sha256'],code=sha(T/'signals43.py'),prior=sha(FB/'design.json'))
    assert m['ctx']==sha(d/'context.npy') and m['score']==sha(d/'scores.npy')
    with np.load(H/'inference'/r['image_id']/'reference.npz') as z:a={k:z[k] for k in ['matrix','fov']}
    return a,tuple(m['info']),tuple(m['shape']),np.load(d/'context.npy'),np.load(d/'scores.npy')
def apply(net,data,device,mode):
    a,info,shape,ctx,s=data
    weights=None if mode=='early' else estimate(net,ctx,s,device)
    maps,(va,vb)=combine(ctx,s,weights)
    keys=EARLY if mode=='early' else LATE if mode=='late' else METHODS
    def field(z):return map_to_field(z,info,shape,a['matrix'],a['fov'])
    out={k:field(maps[k]) for k in keys}
    if mode!='early':
        for j,k in enumerate(['trust_raw','trust_first','trust_second']):out[k]=field(weights[:,:,j])
        out['effective_second']=field(va*vb*weights[:,:,2])
    if mode!='late':
        out['vessel_factor']=field(va)
        out['agreement_factor']=field(vb)
    for k,v in out.items():assert np.isfinite(v).all() and v.min()>=-1e-5 and v.max()<=1.00001
    return out,maps
def process(r,mode,net):
    rid=r['image_id']
    d=T/'maps'/rid
    d.mkdir(exist_ok=True,parents=True)
    path=d/(mode+'.npz')
    fp=d/(mode+'.json')
    start=time.monotonic()
    while not (T/'inputs'/rid/'stamp.json').exists():
        if time.monotonic()-start>2700:raise TimeoutError(rid)
        time.sleep(1)
    sig=dict(inputs=sha(T/'inputs'/rid/'stamp.json'),spec=sha(T/'design.json'),code=sha(__file__),weights=sha(GATE/'net.pt') if net is not None else None)
    if fp.exists():
        assert get(fp)==dict(sig=sig,archive=sha(path))
        return
    data=readcase(r)
    out,maps=apply(net,data,'cuda',mode)
    if mode=='early':
        for k,p in [('base',A/'maps'/rid/'guided.npy'),('feedback',FB/'maps'/rid/'both.npy'),('raw',H/'inference'/rid/'fit_all.npy')]:
            assert np.array_equal(out[k],np.load(p))
    np.savez(path,**out)
    save(fp,dict(sig=sig,archive=sha(path)))
def main(mode):
    torch.set_num_threads(1)
    protocol()
    net=None if mode=='early' else model('cuda')
    rows=fx.old.cohorts()
    start=time.monotonic()
    for i,r in enumerate(rows,1):
        process(r,mode,net)
        if i%25==0 or i==1:print(mode,i,round(time.monotonic()-start,1),flush=True)
    print('Ready',mode,len(rows))
if __name__=='__main__':main(sys.argv[1])
