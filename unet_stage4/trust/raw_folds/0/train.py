from network import *
import random,copy
SEED=241213
STEPS=1600
BATCH=12
P=192

class Patches:
    def __init__(self,rows):
        self.inputs=[]
        self.coords=[[] for _ in range(5)]
        self.rng=np.random.default_rng(SEED)
        for idx,r in enumerate(rows):
            folder=DATA/r['image_id']
            m=get(folder/'stamp.json')
            assert m['source']==r['sha256'] and m['code']==sha(H/'data.py') and m['archive']==sha(folder/'input.npy')
            x=np.load(folder/'input.npy')
            self.inputs.append(x)
            for j in range(5):
                y=np.flatnonzero((x[:,:,5]&(1<<j)) if j<4 else (x[:,:,0]>0))
                if y.size:
                    y=self.rng.choice(y,min(4096,len(y)),replace=False)
                    self.coords[j].append((idx,y))
        print('Samples by type',list(map(len,self.coords)),flush=True)
        assert all(self.coords)
    def batch(self):
        arr=np.empty((BATCH,P,P,6),np.uint8)
        rng=self.rng
        for i in range(BATCH):
            cat=[0,0,1,1,1,2,2,3,4,4,4,4][i]
            choices=self.coords[cat]
            idx,y=choices[rng.integers(len(choices))]
            point=int(y[rng.integers(len(y))])
            dy,dx=divmod(point,SIDE)
            size=int(rng.choice([160,192,192,192,224,256]))
            top,left=np.clip([dy,dx]-rng.integers(size//6,5*size//6,2),0,SIDE-size)
            block=self.inputs[idx][top:top+size,left:left+size]
            if size!=P:
                arr[i,:,:,:5]=cv2.resize(block[:,:,:5],(P,P),interpolation=cv2.INTER_LINEAR)
                arr[i,:,:,5]=cv2.resize(block[:,:,5],(P,P),interpolation=cv2.INTER_NEAREST)
                block=arr[i].copy()
            if rng.integers(2):block=block[::-1]
            if rng.integers(2):block=block[:,::-1]
            if rng.integers(2):block=block.transpose(1,0,2)
            arr[i]=block
        return arr

def loss_fn(out,mask,valid):
    logit=out.float()
    binary=F.binary_cross_entropy_with_logits(logit,mask,reduction='none')
    prob=logit.sigmoid()
    focal=(binary*(prob-mask).abs().pow(1.5)*(1+3*mask)*valid).mean((0,2,3))
    num=(valid*prob*mask).sum((0,2,3))
    den=(valid*(prob+mask)).sum((0,2,3))
    dice=1-(2*num+1)/(den+1)
    loss=3.5*focal+.7*dice
    return .55*loss[0]+.45*loss[1:].mean()

def train(name):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    assert torch.cuda.is_available()
    device='cuda'
    torch.backends.cudnn.benchmark=True
    path=H/(name+'.json')
    rows=get(path)['rows']
    assert get(path)['source']==sha(H/'data.py')
    dest=H/'models'/name
    cfg=dict(ids=[r['image_id'] for r in rows],protocol=sha(path),seed=SEED,batch=BATCH,steps=STEPS,patch=P,
        code={f:sha(H/f) for f in ['network.py','train.py','data.py']})
    lock(dest/'recipe.json',cfg)
    if (dest/'complete.json').exists():
        assert sha(dest/'net.pt')==get(dest/'complete.json')['model']
        print('Already trained',name);return
    loader=Patches(rows)
    net=UNet().to(device,memory_format=torch.channels_last)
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
        x=normalize(batch[:,:5])
        valid=batch[:,:5].any(dim=1,keepdim=True).float()
        label=batch[:,5:6]
        mask=torch.cat([label>0,(label&bits)>0],1).float()
        gain=.78+.44*torch.rand((BATCH,1,1,1),device=device)
        x=(x*gain+.1*torch.randn((BATCH,5,1,1),device=device)+.045*torch.randn_like(x)).contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            out=net(x)
        loss=loss_fn(out,mask,valid)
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
if __name__=='__main__':
    for key in ['fit80','fit_all']:
        deadline=time.monotonic()+1200
        while not (H/(key+'.json')).exists():
            if time.monotonic()>deadline:raise TimeoutError(key)
            time.sleep(3)
        train(key)
