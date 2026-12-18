from data531 import *
STEPS=2200
class Dataset531:
    def __init__(self,info):
        self.pool=[[] for _ in range(5)]
        for m in info:
            path=TR/(m['id']+'.npy')
            assert sha(path)==m['patches']
            x=np.load(path)
            i=0
            for subset,n in zip(self.pool,m['counts']):
                if n:subset.append(x[i:i+n])
                i+=n
            assert len(x)==i
        print('photos in each pool',[len(z) for z in self.pool])
    def batch(self):
        batch=np.empty((32,96,96,11),np.uint8)
        for j in range(32):
            k=0 if j<15 else 1 if j<20 else 2 if j<22 else 3 if j<30 else 4
            t=random.choice(random.choice(self.pool[k]))
            if random.randrange(2):t=t[::-1]
            if random.randrange(2):t=t[:,::-1]
            if random.randrange(2):t=t.transpose(1,0,2)
            batch[j]=t
        return batch
def loss531(z,y):
    p=z.float().sigmoid()
    axes=(0,2,3)
    dice=(2*(p*y).sum(axes)+1)/(p.sum(axes)+y.sum(axes)+1)
    focal=(F.binary_cross_entropy_with_logits(z.float(),y,reduction='none')*(p-y).abs().square()*(1+5*y)).mean(axes)
    term=1-dice+12*focal
    return .46*term[0]+.28*term[1]+.26*term[2]
def train531():
    torch.set_num_threads(2)
    torch.manual_seed(531214)
    random.seed(531214)
    path=ROOT/'train.json'
    info=get(path)
    assert [a['id'] for a in info]==[r['image_id'] for r in sets44()[0]]
    assert all(a['sig']['code']==sha(ROOT/'data531.py') for a in info)
    lock(NET/'recipe.json',dict(training=sha(path),code=sha(__file__),architecture=sha(D44/'fit44.py'),block=sha(H/'network.py'),seed=531214,steps=STEPS,batch=32))
    if (NET/'done.json').exists():
        assert get(NET/'done.json')['model']==sha(NET/'net.pt')
        return
    loader=Dataset531(info)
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
        y=b[:,8:].float()/255
        gain=.78+.44*torch.rand((BATCH44,1,1,1),device='cuda')
        x=(x*gain+.1*torch.randn((BATCH44,8,1,1),device='cuda')+.04*torch.randn_like(x)).contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):z=net(x)
        loss=loss531(z,y)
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
            print(log[-1],flush=True)
            save(NET/'history.json',log)
    torch.save(ema.state_dict(),NET/'net.pt')
    lock(NET/'done.json',dict(recipe=sha(NET/'recipe.json'),model=sha(NET/'net.pt'),device=torch.cuda.get_device_name(),
        params=sum(p.numel() for p in ema.parameters()),seconds=round(time.monotonic()-start,2)))
if __name__=='__main__':train531()
