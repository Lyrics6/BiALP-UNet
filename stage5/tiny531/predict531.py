"""Native tiling. Build independent specialist maps without evaluation masks."""
from data531 import *
def load531(device):
    check=get(NET/'done.json')
    assert sha(NET/'net.pt')==check['model'] and sha(NET/'recipe.json')==check['recipe']
    assert get(NET/'recipe.json')['code']==sha(ROOT/'train531.py')
    net=Local44()
    net.load_state_dict(torch.load(NET/'net.pt',map_location='cpu',weights_only=True))
    return net.eval().to(device,memory_format=torch.channels_last)
@torch.inference_mode()
def predict531(net,rgb,device):
    x=inputs531(rgb)
    h,w=x.shape[:2]
    core,halo=320,40
    nh,nw=(h+core-1)//core,(w+core-1)//core
    pad=cv2.copyMakeBorder(x,halo,halo+nh*core-h,halo,halo+nw*core-w,cv2.BORDER_REFLECT_101)
    out=np.zeros((nh*core,nw*core),np.uint16)
    coords=[(y*core,u*core) for y in range(nh) for u in range(nw)]
    for i in range(0,len(coords),6):
        loc=coords[i:i+6]
        batch=np.stack([pad[y:y+400,u:u+400] for y,u in loc])
        t=(torch.from_numpy(batch).to(device).permute(0,3,1,2).float()-128)/52
        with torch.autocast('cuda',enabled=device=='cuda',dtype=torch.float16):z=net(t)
        p=z[:,:,halo:-halo,halo:-halo].float().sigmoid()
        q=.48*p[:,0]+.30*F.max_pool2d(p[:,1:2],5,1,2)[:,0]+.22*p[:,2]
        assert torch.isfinite(q).all()
        scores=np.rint(65535*q.cpu().numpy()).astype('uint16')
        for (y,u),s in zip(loc,scores):out[y:y+core,u:u+core]=s
    return out[:h,:w].copy()
if __name__=='__main__':
    torch.set_num_threads(2)
    net=load531('cuda')
    start=time.monotonic()
    for i,r in enumerate(ordered45(),1):
        d=CACHE/r['image_id']
        d.mkdir(exist_ok=True)
        dest=d/'tiny.npy'
        meta=d/'tiny.json'
        sig=dict(image=r['sha256'],code=sha(__file__),model=sha(NET/'net.pt'),inputs=sha(ROOT/'data531.py'))
        if meta.exists():
            m=get(meta)
            assert m['sig']==sig and m['data']==sha(dest)
            continue
        assert sha(r['image_path'])==r['sha256']
        out=predict531(net,rgb531(r['image_path']),'cuda')
        np.save(dest,out)
        save(meta,dict(sig=sig,data=sha(dest)))
        if i==1 or i%20==0:print(i,round(time.monotonic()-start,1),out.shape,out.max())
    print('done')
