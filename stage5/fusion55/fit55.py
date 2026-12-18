from patch55 import *
class Batch55:
    def __init__(self,info,name):
        self.context=name=='context'
        self.pool=[[] for _ in range(7 if self.context else 5)]
        for m in info:
            path=P55/(m['id']+'_'+name+'.npy')
            assert sha(path)==m[name]['digest']
            x=np.load(path)
            i=0
            for bank,n in zip(self.pool,m[name]['counts'],strict=True):
                if n:bank.append(x[i:i+n])
                i+=n
            assert i==len(x)
        print(name,[len(z) for z in self.pool])
    def batch(self):
        weights=[4,3,4,4,2,5,2] if self.context else [12,7,8,3,2]
        out=[]
        for pool,weight in zip(self.pool,weights):
            for j in range(weight):
                t=random.choice(random.choice(pool))
                if random.randrange(2):t=t[::-1]
                if random.randrange(2):t=t[:,::-1]
                if random.randrange(2):t=t.transpose(1,0,2)
                out.append(t)
        return np.stack(out)
def loss55(z,y,name):
    p=z.float().sigmoid()
    axes=(0,2,3)
    dice=(2*(p*y).sum(axes)+1)/(p.sum(axes)+y.sum(axes)+1)
    focal=(F.binary_cross_entropy_with_logits(z.float(),y,reduction='none')*(p-y).abs().square()*(1+4*y)).mean(axes)
    term=1-dice+10*focal
    if name=='context':return .53*term[0]+.31*term[1]+.16*term[2]
    return .52*term[0]+.26*term[1]+.22*term[2]
def train55(name):
    torch.set_num_threads(2)
    seed=55141 if name=='context' else 55142
    STEPS=2000
    batch=24 if name=='context' else 32
    NET=N55/name
    NET.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)
    path=D55/'train.json'
    info=get(path)
    assert [m['id'] for m in info]==[r['image_id'] for r in sets44()[0]]
    assert all(m['sig']['code']==sha(D55/'patch55.py') for m in info)
    lock(NET/'recipe.json',dict(training=sha(path),code=sha(__file__),architecture=sha(D44/'fit44.py'),block=sha(H/'network.py'),seed=seed,steps=STEPS,batch=batch))
    if (NET/'done.json').exists():
        assert get(NET/'done.json')['model']==sha(NET/'net.pt')
        return
    loader=Batch55(info,name)
    net=Local44().to('cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0002,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=STEPS,pct_start=.08,div_factor=12,final_div_factor=30)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    log=[];interval=[]
    start=time.monotonic()
    for i in range(1,STEPS+1):
        b=torch.from_numpy(loader.batch()).to('cuda').permute(0,3,1,2)
        x=(b[:,:8].float()-128)/52
        if name=='context':x[:,5:7]=b[:,5:7].float()/128
        y=b[:,8:].float()/255
        gain=.78+.44*torch.rand((batch,1,1,1),device='cuda')
        x=(x*gain+.1*torch.randn((batch,8,1,1),device='cuda')+.04*torch.randn_like(x)).contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):z=net(x)
        loss=loss55(z,y,name)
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
            if i%400==0 or i==10:print(name,log[-1],flush=True)
            save(NET/'history.json',log)
    torch.save(ema.state_dict(),NET/'net.pt')
    lock(NET/'done.json',dict(recipe=sha(NET/'recipe.json'),model=sha(NET/'net.pt'),device=torch.cuda.get_device_name(),
        params=sum(p.numel() for p in ema.parameters()),seconds=round(time.monotonic()-start,2)))

if __name__=='__main__':
    for task in ['context','micro']:train55(task)
