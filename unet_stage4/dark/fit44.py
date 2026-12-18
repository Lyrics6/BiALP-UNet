"""Patch-wise training on the fixed 299 photos. Oversample tiny targets and hard negatives."""
from spots44 import *
from network import Block
import copy,random
STEPS44=2400
SEED44=441213
BATCH44=32
MODEL44=D44/'model'
class Local44(nn.Module):
    def __init__(self):
        super().__init__()
        widths=[16,32,64,96]
        self.down=nn.ModuleList(Block(n,m) for n,m in zip([8]+widths,widths))
        self.up=nn.ModuleList(Block(n+m,m) for n,m in reversed(list(zip(widths[1:],widths[:-1]))))
        self.head=nn.Conv2d(16,3,1)
    def forward(self,x):
        skip=[]
        for i,b in enumerate(self.down):
            x=b(F.max_pool2d(x,2) if i else x)
            skip.append(x)
        for b,y in zip(self.up,reversed(skip[:-1])):
            x=b(torch.cat([F.interpolate(x,scale_factor=2),y],1))
        return self.head(x)
def norm44(x):
    x=x.float()
    x[:,:5]=(x[:,:5]-128)/52
    x[:,5:7]=x[:,5:7]/128
    x[:,7:]=(x[:,7:]-128)/52
    return x
class Sample44:
    def __init__(self,info):
        self.pool=[[] for _ in range(5)]
        for item in info:
            d=D44/'cache'/item['id']
            x=np.load(d/'x.npy',mmap_mode='r')
            with np.load(d/'points.npz') as pts:
                for i in range(4):
                    p=pts[str(i)]
                    if len(p):self.pool[i].append((x,p))
            self.pool[4].append((x,None))
        print('pool photos',[len(z) for z in self.pool])
    def batch(self):
        n=96
        batch=np.empty((BATCH44,n,n,9),np.uint8)
        for j in range(BATCH44):
            k=0 if j<8 else 1 if j<15 else 2 if j<21 else 3 if j<30 else 4
            x,p=random.choice(self.pool[k])
            h,w=x.shape[:2]
            if k==4:y,u=random.randrange(h-n),random.randrange(w-n)
            else:
                a,b=random.choice(p[:80] if k==3 and j%2 else p)
                y=min(h-n,max(0,int(a)-random.randint(16,80)))
                u=min(w-n,max(0,int(b)-random.randint(16,80)))
            t=x[y:y+n,u:u+n]
            if random.randrange(2):t=t[::-1]
            if random.randrange(2):t=t[:,::-1]
            if random.randrange(2):t=t.transpose(1,0,2)
            batch[j]=t
        return batch
def loss44(logits,y):
    z=logits.float()
    p=z.sigmoid()
    axes=(0,2,3)
    dice=(2*(p*y).sum(axes)+1)/(p.sum(axes)+y.sum(axes)+1)
    focal=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*(p-y).abs().square()*(1+4*y)).mean(axes)
    return ((1-dice)+8*focal).mean()
def train44():
    torch.set_num_threads(2)
    torch.manual_seed(SEED44)
    random.seed(SEED44)
    torch.backends.cudnn.benchmark=True
    path=D44/'train_manifest.json'
    info=get(path)
    assert [x['id'] for x in info]==[r['image_id'] for r in sets44()[0]]
    assert all(x['code']==sha(D44/'spots44.py') for x in info)
    lock(MODEL44/'recipe.json',dict(training=sha(path),code=sha(__file__),block=sha(H/'network.py'),seed=SEED44,steps=STEPS44,batch=BATCH44))
    if (MODEL44/'done.json').exists():
        assert get(MODEL44/'done.json')['model']==sha(MODEL44/'net.pt')
        return
    loader=Sample44(info)
    net=Local44().to('cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0002,fused=True)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.002,total_steps=STEPS44,pct_start=.08,div_factor=12,final_div_factor=30)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    log=[];interval=[]
    start=time.monotonic()
    for i in range(1,STEPS44+1):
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
            save(MODEL44/'history.json',log)
    torch.save(ema.state_dict(),MODEL44/'net.pt')
    lock(MODEL44/'done.json',dict(recipe=sha(MODEL44/'recipe.json'),model=sha(MODEL44/'net.pt'),device=torch.cuda.get_device_name(),
        params=sum(p.numel() for p in ema.parameters()),seconds=round(time.monotonic()-start,2)))
if __name__=='__main__':train44()
