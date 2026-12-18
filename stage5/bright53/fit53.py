"""Independent bright-lesion specialist, using 4.4's architecture and loss, no weight transfer."""
from samples53 import *
import copy, random
STEPS53=2400
class Sample53:
    def __init__(self,info):
        self.pool=[[] for _ in range(5)]
        for m in info:
            d=D53/'training'/m['id']
            path=d/'patches.npy'
            assert sha(path)==m['patches']
            x=np.load(path)
            i=0
            for subset,n in zip(self.pool,m['pools']):
                if n:subset.append(x[i:i+n])
                i+=n
            assert len(x)==i
        print('training photos per pool',[len(z) for z in self.pool],flush=True)
    def batch(self):
        batch=np.empty((BATCH44,96,96,9),np.uint8)
        for j in range(BATCH44):
            k=0 if j<9 else 1 if j<16 else 2 if j<21 else 3 if j<30 else 4
            t=random.choice(random.choice(self.pool[k]))
            if random.randrange(2):t=t[::-1]
            if random.randrange(2):t=t[:,::-1]
            if random.randrange(2):t=t.transpose(1,0,2)
            batch[j]=t
        return batch
def train53():
    torch.set_num_threads(2)
    torch.manual_seed(SEED53)
    random.seed(SEED53)
    torch.backends.cudnn.benchmark=True
    path=D53/'train.json'
    info=get(path)
    assert [x['id'] for x in info]==[r['image_id'] for r in sets44()[0]]
    assert all(x['sig']['code']==sha(D53/'samples53.py') for x in info)
    lock(M53/'recipe.json',dict(training=sha(path),code=sha(__file__),architecture=sha(D44/"fit44.py"),block=sha(H/'network.py'),seed=SEED53,steps=STEPS53,batch=BATCH44))
    if (M53/'done.json').exists():
        assert get(M53/'done.json')['model']==sha(M53/'net.pt')
        return
    loader=Sample53(info)
    net=Local44().to('cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0002,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=STEPS53,pct_start=.08,div_factor=12,final_div_factor=30)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    log=[];interval=[]
    start=time.monotonic()
    for i in range(1,STEPS53+1):
        b=torch.from_numpy(loader.batch()).to('cuda').permute(0,3,1,2)
        x=norm44(b[:,:8])
        y=b[:,8:]
        y=torch.cat([y>0,(y&1)>0,(y&2)>0],1).float()
        gain=.78+.44*torch.rand((BATCH44,1,1,1),device='cuda')
        x=(x*gain+.1*torch.randn((BATCH44,8,1,1),device='cuda')+.04*torch.randn_like(x)).contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):z=net(x)
        loss=loss44(z,y)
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
            save(M53/'history.json',log)
    torch.save(ema.state_dict(),M53/'net.pt')
    lock(M53/'done.json',dict(recipe=sha(M53/'recipe.json'),model=sha(M53/'net.pt'),device=torch.cuda.get_device_name(),
        params=sum(p.numel() for p in ema.parameters()),seconds=round(time.monotonic()-start,2)))
if __name__=='__main__':train53()
