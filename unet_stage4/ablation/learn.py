"""A. Specialist U-Net for MA/HE. C. Matched U-Net with PCA input."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from train import *
from network import *
def signature(name):
    if name=='specialist':return 'raw'
    return sha(ROOT/'train_features.json')
def architecture(name):
    net=UNet()
    if name=='specialist':
        net.head=nn.Conv2d(24,3,1)
    elif name=='guided':
        net.down[0][0]=nn.Conv2d(12,24,3,padding=1,bias=False)
    else:raise KeyError(name)
    return net

class Sampler(Patches):
    def __init__(self,rows,name):
        super().__init__(rows)
        self.dark=name=='specialist'
        self.channels=5 if self.dark else 12
        if not self.dark:
            spec=get(ROOT/'train_features.json')
            for i,r in enumerate(rows):
                path=ROOT/'training'/r['image_id']/'guided.npy'
                assert sha(path)==spec['archives'][r['image_id']]
                orig=self.inputs[i]
                self.inputs[i]=np.concatenate((orig[:,:,:5],np.load(path),orig[:,:,5:]),axis=2)
    def batch(self):
        rng=self.rng
        c=self.channels
        arr=np.empty((BATCH,P,P,c+1),np.uint8)
        for i in range(BATCH):
            cat=([0,0,0,0,0,1,1,1,1,4,4,4] if self.dark else [0,0,1,1,1,2,2,3,4,4,4,4])[i]
            choices=self.coords[cat]
            idx,y=choices[rng.integers(len(choices))]
            dy,dx=divmod(int(y[rng.integers(len(y))]),SIDE)
            size=int(rng.choice([112,128,144,160,192,192] if self.dark else [160,192,192,192,224,256]))
            top,left=np.clip([dy,dx]-rng.integers(size//6,5*size//6,2),0,SIDE-size)
            block=self.inputs[idx][top:top+size,left:left+size]
            if size!=P:
                arr[i,:,:,:c]=cv2.resize(block[:,:,:c],(P,P),interpolation=cv2.INTER_LINEAR)
                arr[i,:,:,c]=cv2.resize(block[:,:,c],(P,P),interpolation=cv2.INTER_NEAREST)
                block=arr[i].copy()
            if rng.integers(2):block=block[::-1]
            if rng.integers(2):block=block[:,::-1]
            if rng.integers(2):block=block.transpose(1,0,2)
            arr[i]=block
        return arr

def dark_loss(out,mask,valid):
    logits=out.float()
    p=logits.sigmoid()
    bce=F.binary_cross_entropy_with_logits(logits,mask,reduction='none')
    dims=(0,2,3)
    focal=(valid*bce*(p-mask).abs().pow(2)*(1+14*mask)).mean(dims)
    tp=(valid*p*mask).sum(dims)
    fn=(valid*(1-p)*mask).sum(dims)
    fp=(valid*p*(1-mask)).sum(dims)
    loss=8*focal+.55*(1-(tp+1)/(tp+.65*fn+.35*fp+1))
    return .5*loss[0]+.25*(loss[1]+loss[2])

def train(name):
    steps=STEPS
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    assert torch.cuda.is_available()
    device='cuda'
    torch.backends.cudnn.benchmark=True
    path=H/'fit_all.json'
    rows=get(path)['rows']
    assert get(path)['source']==sha(H/'data.py')
    dest=ROOT/name
    cfg=dict(ids=[r['image_id'] for r in rows],protocol=sha(path),seed=SEED,batch=BATCH,steps=steps,patch=P,
        code={f:sha(H/f) for f in ['network.py','train.py','data.py']},experiment=sha(__file__),mode=name,features=signature(name))
    lock(dest/'recipe.json',cfg)
    if (dest/'complete.json').exists():
        assert sha(dest/'net.pt')==get(dest/'complete.json')['model']
        print('Already trained',name);return
    loader=Sampler(rows,name)
    net=architecture(name).to(device,memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0002,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0018,total_steps=STEPS,pct_start=.09,div_factor=12,final_div_factor=30)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    bits=torch.tensor([1,2,4,8],device=device)[None,:,None,None]
    print(name,len(rows),sum(p.numel() for p in net.parameters()),torch.cuda.get_device_name(),flush=True)
    log=[];interval=[]
    start=time.monotonic()
    for i in range(1,STEPS+1):
        batch=torch.from_numpy(loader.batch()).to(device).permute(0,3,1,2)
        x=normalize(batch[:,:-1])
        valid=batch[:,:5].any(dim=1,keepdim=True).float()
        label=batch[:,-1:]
        mask=torch.cat([(label&3)>0,(label&bits[:,:2])>0],1).float() if name=='specialist' else torch.cat([label>0,(label&bits)>0],1).float()
        gain=.78+.44*torch.rand((BATCH,1,1,1),device=device)
        x=(x*gain+.1*torch.randn((BATCH,x.shape[1],1,1),device=device)+.045*torch.randn_like(x)).contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            out=net(x)
        loss=dark_loss(out,mask,valid) if name=="specialist" else loss_fn(out,mask,valid)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        scaler.step(opt)
        scaler.update()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.025,1/i))
            for b,b1 in zip(ema.buffers(),net.buffers()):b.copy_(b1)
        interval.append(loss.detach())
        if i%100==0 or i==10:
            value=float(torch.stack(interval).mean())
            assert np.isfinite(value)
            interval=[]
            log.append(dict(step=i,loss=value,seconds=round(time.monotonic()-start,1)))
            print(name,log[-1],flush=True)
            save(dest/'history.json',log)
    torch.save(ema.state_dict(),dest/'net.pt')
    lock(dest/'complete.json',dict(recipe=sha(dest/'recipe.json'),model=sha(dest/'net.pt'),device=torch.cuda.get_device_name(),
        params=sum(p.numel() for p in ema.parameters()),seconds=round(time.monotonic()-start,2)))

if __name__=='__main__':train(sys.argv[1])
