"""Generate dense neural responses without reference labels."""
from patch55 import *
NETWORKS55=['context','micro']
def network55(name,device):
    model_dir=N55/name
    record=get(model_dir/'done.json')
    recipe=get(model_dir/'recipe.json')
    assert sha(model_dir/'net.pt')==record['model'] and record['recipe']==sha(model_dir/'recipe.json')
    assert recipe['code']==sha(D55/'fit55.py') and recipe['architecture']==sha(D44/'fit44.py')
    net=Local44()
    net.load_state_dict(torch.load(model_dir/'net.pt',map_location='cpu',weights_only=True))
    return net.eval().to(device,memory_format=torch.channels_last)
@torch.inference_mode()
def heads55(net,x,device,name):
    h,w=x.shape[:2]
    core,halo=320,40
    nh,nw=(h+core-1)//core,(w+core-1)//core
    pad=cv2.copyMakeBorder(x,halo,halo+nh*core-h,halo,halo+nw*core-w,cv2.BORDER_REFLECT_101)
    context=name=='context'
    out=np.zeros((3 if context else 1,nh*core,nw*core),np.uint16)
    coords=[(y*core,u*core) for y in range(nh) for u in range(nw)]
    for i in range(0,len(coords),6):
        loc=coords[i:i+6]
        v=np.stack([pad[y:y+400,u:u+400] for y,u in loc])
        batch=torch.from_numpy(v).to(device).permute(0,3,1,2).float()
        t=(batch-128)/52
        if context:t[:,5:7]=batch[:,5:7]/128
        with torch.autocast('cuda',enabled=device=='cuda',dtype=torch.float16):z=net(t)
        q=z[:,:,halo:-halo,halo:-halo].float().sigmoid()
        if not context:q=.63*q[:,:1]+.23*F.max_pool2d(q[:,1:2],3,1,1)+.14*q[:,2:]
        assert torch.isfinite(q).all()
        scores=np.rint(q.cpu().numpy()*65535).astype('uint16')
        for (y,u),s in zip(loc,scores):out[:,y:y+core,u:u+core]=s
    return out[:,:h,:w].copy()
def infer55(name):
    net=network55(name,'cuda')
    start=time.monotonic()
    for i,r in enumerate(ordered45(),1):
        rid=r['image_id']
        d=C55/rid
        d.mkdir(exist_ok=True)
        dest=d/(name+'.npy')
        meta=dest.with_suffix('.json')
        sig=dict(source=r['sha256'],code=sha(__file__),weights=sha(N55/name/'net.pt'),features=sha(D55/'patch55.py'),native=sha(ROOT/'data531.py'))
        if meta.exists():
            info=get(meta)
            assert info['sig']==sig and info['digest']==sha(dest)
            continue
        if name=='context':
            dark=D44/'cache'/rid
            assert get(dark/'info.json')['source']==r['sha256']
            x=context55(np.load(dark/'x.npy',mmap_mode='r'))
        else:
            assert r['sha256']==sha(r['image_path'])
            x=inputs531(rgb531(r['image_path']))
        out=heads55(net,x,'cuda',name)
        np.save(dest,out)
        save(meta,dict(sig=sig,digest=sha(dest)))
        if i==1 or i%40==0:print(name,i,round(time.monotonic()-start,1),out.max(axis=(1,2)))
    print(name,'done')
if __name__=='__main__':
    torch.set_num_threads(2)
    for name in NETWORKS55:
        start=time.monotonic()
        while not (N55/name/'done.json').exists():
            if time.monotonic()-start>700:raise TimeoutError(name)
            time.sleep(2)
        infer55(name)
