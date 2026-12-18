"""Label-free tiled local inference. All inputs are pre-repair photo or frozen upstream masks."""
from fit44 import *
ARMS44=['ring','net','screen','soft']
def load44(device):
    assert sha(MODEL44/'net.pt')==get(MODEL44/'done.json')['model']
    assert get(MODEL44/'recipe.json')['code']==sha(D44/'fit44.py')
    net=Local44()
    net.load_state_dict(torch.load(MODEL44/'net.pt',map_location='cpu',weights_only=True))
    return net.to(device,memory_format=torch.channels_last).eval()
@torch.inference_mode()
def predict44(net,x,device):
    h,w=x.shape[:2]
    core,halo=320,40
    nh,nw=(h+core-1)//core,(w+core-1)//core
    t=norm44(torch.from_numpy(x).permute(2,0,1)[None].to(device))
    t=F.pad(t,(halo,halo+nw*core-w,halo,halo+nh*core-h),'reflect')
    tiles=t.unfold(2,core+halo*2,core).unfold(3,core+halo*2,core).permute(0,2,3,1,4,5).flatten(0,2)
    responses=[]
    for chunk in tiles.split(6):
        with torch.autocast('cuda',enabled=device=='cuda',dtype=torch.float16):
            z=net(chunk.contiguous(memory_format=torch.channels_last))
        p=z[:,:,halo:-halo,halo:-halo].float().sigmoid()
        responses.append(.5*p[:,0]+.5*torch.maximum(p[:,1],.85*p[:,2]))
    return torch.cat(responses).reshape(nh,nw,core,core).transpose(1,2).reshape(nh*core,nw*core)[:h,:w].cpu().numpy()
def arms44(score,prob):
    valid=score!=255
    ring=score.astype('f')*.25*valid
    ring=ring/(ring+12.)
    net=prob*valid
    # direct compact contrast, unconstrained neural score, hard support, soft support
    near=cv2.dilate(ring,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    return dict(ring=ring,net=net,screen=net*(near>=.2),soft=net*(.68+.32*near))
def project44(arms,a,shape):
    out={}
    for k,z in arms.items():
        h,w=z.shape
        out[k]=map_to_field(z,(w,h,0,0),shape,a['matrix'],a['fov'])
    return out
def field44(rid):
    with np.load(H/'inference'/rid/'reference.npz') as z:return {k:z[k] for k in ['fov','matrix']}
def maps44(rid):
    d=D44/'cache'/rid
    return arms44(np.load(d/'score.npy'),np.load(d/'pred.npy').astype('f')/65535.)
def infer44():
    torch.set_num_threads(2)
    net=load44('cuda')
    start=time.monotonic()
    test=sets44()[1]
    for i,r in enumerate(sorted(test,key=lambda r:r['role']!='lesion_dev'),1):
        rid=r['image_id']
        d=D44/'cache'/rid
        while not (d/'info.json').exists():
            if time.monotonic()-start>1200:raise TimeoutError(rid)
            time.sleep(2)
        rec=get(d/'info.json')
        assert rec['source']==r['sha256'] and rec['code']==sha(D44/'spots44.py')
        sig=dict(code=sha(__file__),model=sha(MODEL44/'net.pt'),input=sha(d/'info.json'))
        if (d/'pred.json').exists():
            assert get(d/'pred.json')==dict(sig=sig,archive=sha(d/'field.npz'),dense=sha(d/'pred.npy'))
            continue
        z=predict44(net,np.load(d/'x.npy'),'cuda')
        assert np.isfinite(z).all()
        np.save(d/'pred.npy',np.uint16(np.rint(z*65535)))
        np.savez(d/'field.npz',**project44(maps44(rid),field44(rid),rec['shape']))
        save(d/'pred.json',dict(sig=sig,archive=sha(d/'field.npz'),dense=sha(d/'pred.npy')))
        if i%20==0 or i==1:print(i,r['role'],round(time.monotonic()-start,1))
    print('Done',len(test))
if __name__=='__main__':infer44()
