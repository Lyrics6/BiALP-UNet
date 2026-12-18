"""Matched full-frame and overlapped-window inference on the same 12 channels."""
from fit import *
# basic_fusion has its own prepare.py. Release this module name for the upstream imports.
if Path(sys.modules['prepare'].__file__).resolve()==HERE/'prepare.py':
    sys.modules['resolution_prepare']=sys.modules.pop('prepare')
import factorial as fx
from network import normalize,images_to_scores,map_to_field
from concurrent.futures import ThreadPoolExecutor
SIDES=[960,1536,1920]
TILE=384
STEP=288
KEYS=[str(side)+suffix for side in SIDES for suffix in ['F','W']]
def plan():
    fx.config()
    assert fx.config()['raw12']==.7
    lock(HERE/'protocol.json',dict(arms=KEYS,tile=TILE,stride=STEP,seed=learn.SEED,training=sha(H/'fit_all.json'),
        previous=sha(A/'selection.json'),code={p:sha(HERE/p) for p in ['prepare.py','fit.py','windows.py']},
        inputs='Identical frozen PCA guidance. Native RGB and label masks regenerated at each target size. No extra post-fusion or rescue.',
        training_protocol='299, AdamW schedule and patch sizes unchanged from raw12, one 1600-update run per grid. Same weights for F and W.',
        selection='Per-arm max macro Dice on prior development 80, threshold 0.050..0.950 step .025. Fixed .700 sensitivity analysis. Report prior 44 and prior 40 separately and 32 normal.',
        metrics='Same prior canvas. Separately check native masks in corresponding original field. Contrast W vs F, F vs 960F, W vs 960F and interaction.'))
def pack(rgb,ctx,side):
    x,info=grid(side)(rgb)
    v=resize_guidance(ctx,rgb.shape,info,side)
    return np.concatenate([x,v],axis=2),info
def coords(side):
    starts=list(range(0,side-TILE+1,STEP))
    if starts[-1]!=side-TILE:starts.append(side-TILE)
    assert all(x%16==0 for x in starts)
    return [(i,j) for i in starts for j in starts]
@torch.inference_mode()
def sliding(net,x,device,batch=4):
    side=x.shape[0]
    starts=coords(side)
    a=torch.from_numpy(x).permute(2,0,1).to(device)
    z=torch.zeros((side,side),device=device)
    den=torch.zeros_like(z)
    win=torch.hann_window(TILE,periodic=False,device=device).clamp(min=.02)
    window=win[:,None]*win[None,:]
    for pos in range(0,len(starts),batch):
        seq=starts[pos:pos+batch]
        block=normalize(torch.stack([a[:,y:y+TILE,x0:x0+TILE] for y,x0 in seq]))
        def call(t):return net(t.contiguous(memory_format=torch.channels_last)).float().sigmoid()
        p=(call(block)+call(block.flip(-1)).flip(-1))*.5
        scores=(.65*p[:,0]+.35*p[:,1:].amax(1))*window
        for k,(y,x0) in enumerate(seq):
            z[y:y+TILE,x0:x0+TILE]+=scores[k]
            den[y:y+TILE,x0:x0+TILE]+=window
    assert den.min()>0
    return (z/den).cpu().numpy()
def load_image(r,side):
    rid=r['image_id']
    ctx=A/'context'/rid
    assert sha(r['image_path'])==r['sha256'] and sha(ctx/'guided.npy')==get(ctx/'stamp.json')['archive']
    with Image.open(r['image_path']) as im:
        rgb=np.array(im.convert('RGB'))
        shape=im.size
    x,info=pack(rgb,np.load(ctx/'guided.npy'),side)
    return x,info,shape
def destination(r,side):return HERE/'maps'/str(side)/r['image_id']
def process(net,r,side,data):
    rid=r['image_id']
    folder=destination(r,side)
    folder.mkdir(exist_ok=True,parents=True)
    x,info,shape=data
    meta=dict(source=r['sha256'],model=sha(weights(side)/'net.pt'),spec=sha(HERE/'protocol.json'),shape=list(shape),info=list(info),files={},seconds={})
    with np.load(H/'inference'/rid/'reference.npz') as a:
        for suffix in ['F','W']:
            t=time.monotonic()
            val=(images_to_scores if suffix=='F' else sliding)(net,x,'cuda')
            meta['seconds'][suffix]=round(time.monotonic()-t,5)
            assert np.isfinite(val).all() and 0<=val.min()<=val.max()<=1
            v=map_to_field(val,info,shape,a['matrix'],a['fov'])
            if side==960 and suffix=='F':
                previous=np.load(A/'maps'/rid/'guided.npy')
                meta['parity']=float(abs(previous-v).max())
                assert np.array_equal(previous>.7,v>.7) and meta['parity']<1e-5
            np.save(folder/(suffix+'.npy'),v)
            meta['files'][suffix]=sha(folder/(suffix+'.npy'))
            if r['role'] in ['fresh','lesion_confirm']:
                w,h,l,b=info
                np.save(folder/(suffix+'_native.npy'),val[b:b+h,l:l+w])
                meta['files'][suffix+'_native']=sha(folder/(suffix+'_native.npy'))
    save(folder/'meta.json',meta)
def run(side):
    plan()
    torch.set_num_threads(1)
    net=network(side)
    rows=fx.old.cohorts()
    start=time.monotonic()
    queue=[]
    for r in rows:
        dest=destination(r,side)
        if (dest/'meta.json').exists():
            z=get(dest/'meta.json')
            assert z['source']==r['sha256'] and z['model']==sha(weights(side)/'net.pt') and z['spec']==sha(HERE/'protocol.json')
            for k,h in z['files'].items():assert h==sha(dest/(k+'.npy'))
            continue
        queue.append(r)
    with ThreadPoolExecutor(2) as pool:
        futures={i:pool.submit(load_image,r,side) for i,r in enumerate(queue[:3])}
        for i,r in enumerate(queue):
            data=futures.pop(i).result()
            if i+3<len(queue):futures[i+3]=pool.submit(load_image,queue[i+3],side)
            process(net,r,side,data)
            if (i+1)%20==0 or i==0:print('Scored',side,i+1,round(time.monotonic()-start,1),'peak GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    print('Complete',side,len(rows))
if __name__=='__main__':
    for side in map(int,sys.argv[1:]):
        while not (weights(side)/'complete.json').exists():time.sleep(3)
        run(side)
