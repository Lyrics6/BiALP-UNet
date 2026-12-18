"""Paired 2^4 design: common DDR warmup per BCD, matched update budgets."""
from prepare import *
import torch,copy,itertools,sys
from torch import nn
from torch.nn import functional as F
WEIGHTS=H/'models'
SIDE=128
BATCH=12
WARM=360
STEPS=280
SEED=620391
ORDER=['','BCD','B','C','D','BC','BD','CD']
BUDGETS=[.0008,.002,.004]
def tag(arm):return arm or 'plain'
def setup():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
class Block(nn.Sequential):
    def __init__(self,n,m):
        super().__init__(nn.Conv2d(n,m,3,padding=1,bias=False),nn.BatchNorm2d(m),nn.SiLU(),
                         nn.Conv2d(m,m,3,padding=1,bias=False),nn.BatchNorm2d(m),nn.SiLU())
class Net(nn.Module):
    def __init__(self,split):
        super().__init__()
        c=[16,32,48,80]
        self.down=nn.ModuleList([Block(i,j) for i,j in zip([8]+c,c)])
        self.up=nn.ModuleList([Block(m+n,n) for m,n in zip(c[:0:-1],c[-2::-1])])
        self.head=nn.Conv2d(16,2 if split else 1,1)
    def forward(self,z):
        saved=[]
        for j,layer in enumerate(self.down):
            z=layer(F.avg_pool2d(z,2) if j else z)
            saved.append(z)
        for layer,prev in zip(self.up,saved[-2::-1]):
            z=layer(torch.cat([F.interpolate(z,scale_factor=2,mode='nearest'),prev],1))
        return self.head(z)
def lossfn(z,y,focus,split):
    if not split:y=torch.amax(y,dim=1,keepdim=True)
    z=z.float()
    p=z.sigmoid()
    ax=(0,2,3)
    tp=(p*y).sum(ax)
    beta=.72 if focus else .5
    tversky=(tp+1)/((1-beta)*p.sum(ax)+beta*y.sum(ax)+1)
    hard=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*(p-y).abs().square()*(1+4*y)).mean(ax)
    return (1-tversky+9*hard).mean()
class Bank:
    def __init__(self):
        self.rows=get(H/'split.json')
        data=get(H/'inputs.json')
        assert data['split']==sha(H/'split.json') and data['code']==sha(H/'prepare.py')
        self.meta=data['meta']
        self.ids=[i for i,r in enumerate(self.rows) if r['role'] in ['fit','TJ']]
        assert self.ids==list(range(359))
        self.base=[i for i in self.ids if self.rows[i]['role']=='fit']
        self.T=[i for i in self.ids if self.rows[i]['role']=='TJ']
        block=512**2+256**2
        self.buf=torch.empty((len(self.ids),block,10),device='cuda',dtype=torch.uint8)
        for i in self.ids:
            r=self.rows[i];a=np.load(CACHE/(r['key']+'.npy'))[:,:,:10].copy()
            t=cv2.resize(a,(256,256),interpolation=cv2.INTER_AREA)
            self.buf[i].copy_(torch.from_numpy(np.concatenate([a.reshape(-1,10),t.reshape(-1,10)])))
        self.buf=self.buf.view(-1,10)
        self.pools={}
    def pool(self,ids):
        key=tuple(ids)
        if key in self.pools:return self.pools[key]
        pools={}
        for cat in ['centers','large']:
            for j in (0,1):
                pools[cat,j]=[(i,self.meta[i][cat][j]) for i in ids if self.meta[i][cat][j]]
                assert pools[cat,j]
        pools['random']=[(i,None) for i in ids]
        self.pools[key]=pools
        return pools
    def coords(self,arm,fold,steps,seed):
        rng=random.Random(seed)
        base=self.pool(self.base)
        extra=[i for i in self.T if self.rows[i]['fold']!=fold] if 'A' in arm else []
        mixed=self.pool(extra) if extra else None
        assert not extra or len(extra)==48
        result=[];seen=set()
        for step in range(steps):
            for j in range(BATCH):
                use_ext=mixed is not None and (step+j)%3==0
                pool=mixed if use_ext else base
                category=('large' if 'D' in arm and j<4 else 'centers',j%2) if j<8 else 'random'
                i,choices=rng.choice(pool[category])
                seen.add(i)
                if choices:cx,cy=rng.choice(choices)
                else:cx,cy=rng.randrange(512),rng.randrange(512)
                wide='B' in arm and ((step+j//2)%2==1)
                side=256 if wide else 512
                def loc(p):
                    return min(max(round(p*side/512)-rng.randrange(24,105),0),side-SIDE)
                x,y=loc(cx),loc(cy)
                sx,sy=rng.choice([-1,1]),rng.choice([-1,1])
                start=i*(512**2+256**2)+(512**2 if wide else 0)+(y+(SIDE-1 if sy<0 else 0))*side+x+(SIDE-1 if sx<0 else 0)
                dx,dy=sx,sy*side
                if rng.randrange(2):dx,dy=dy,dx
                result.append([start,dx,dy])
        assert set(extra)==seen.intersection(self.T)
        return torch.tensor(result,dtype=torch.long,device='cuda').view(steps,BATCH,3,1,1),sorted(self.rows[i]['key'] for i in seen)
def model(arm):
    return Net('C' in arm).to('cuda',memory_format=torch.channels_last)
def one(bank,arm,fold,warm):
    name=tag(arm)+('_warm' if warm else '_'+str(fold))
    path=WEIGHTS/name;path.mkdir(exist_ok=True)
    parent=None if warm else WEIGHTS/(tag(arm.replace('A',''))+'_warm')/'net.pt'
    seed=SEED if warm else SEED+1
    steps=WARM if warm else STEPS
    cfg=dict(arm=arm,fold=fold,warm=warm,parent=sha(parent) if parent else None,seed=seed,steps=steps,batch=BATCH,code=sha(Path(__file__)),data=sha(H/'inputs.json'))
    lock(path/'config.json',cfg)
    if (path/'done.json').exists():
        assert get(path/'done.json')['sha']==sha(path/'net.pt')
        return
    torch.manual_seed(seed)
    net=model(arm)
    if parent:net.load_state_dict(torch.load(parent,map_location='cuda',weights_only=True))
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    lr=torch.tensor(.0002,device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0002,fused=True,capturable=True)
    coord,seen=bank.coords(arm,fold,steps,seed)
    cx=torch.arange(SIDE,device='cuda').view(1,1,-1)
    cy=cx.transpose(1,2)
    static=coord[0].clone()
    schedule=torch.tensor([(.0025 if warm else .0015)*min(1,(i+3)/25)*(.10+.90*(1+math.cos(math.pi*i/steps))*.5) for i in range(steps)],device='cuda')
    src=list(net.parameters());dst=list(ema.parameters())
    def step():
        opt.zero_grad(set_to_none=True)
        idx=static[:,0]+cx*static[:,1]+cy*static[:,2]
        b=bank.buf[idx]
        v=(b[:,:,:,:8].float()-128)/48
        x=(v*(.8+.4*torch.rand(BATCH,1,1,1,device='cuda'))+.09*torch.randn(BATCH,1,1,8,device='cuda')+.025*torch.randn_like(v)).permute(0,3,1,2)
        y=b[:,:,:,8:].permute(0,3,1,2).float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x)
        loss=lossfn(z,y,'D' in arm,'C' in arm)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(dst,src,.06)
            for b,c in zip(ema.buffers(),net.buffers()):b.copy_(c)
        return loss.detach()
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    start=time.monotonic();hist=[]
    with torch.cuda.stream(s):
        for n in range(4):
            static.copy_(coord[n]);lr.copy_(schedule[n]);step()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=s):loss=step()
        interval=[]
        for i in range(4,steps):
            static.copy_(coord[i]);lr.copy_(schedule[i]);graph.replay()
            interval.append(loss.clone())
            if (i+1)%100==0 or i+1==steps:
                value=float(torch.stack(interval).mean())
                assert math.isfinite(value)
                hist.append([i+1,round(value,5),round(time.monotonic()-start,2)])
                interval=[]
    torch.cuda.current_stream().wait_stream(s)
    assert all(bool(torch.isfinite(p).all()) for p in ema.parameters())
    torch.save(ema.state_dict(),path/'net.pt')
    dump(path/'done.json',dict(sha=sha(path/'net.pt'),history=hist,seen=seen))
    print(name,len(seen),hist,flush=True)
def main():
    setup();WEIGHTS.mkdir(exist_ok=True)
    lock(H/'design.json',dict(order=ORDER,budgets=BUDGETS,main=.002,warm=WARM,steps=STEPS,batch=BATCH,seed=SEED,inputs=sha(H/'inputs.json')))
    bank=Bank()
    print('bank ready',torch.cuda.get_device_name(),flush=True)
    for combo in ORDER:
        one(bank,combo,0,True)
        one(bank,combo,0,False)
        for fold in range(1,6):one(bank,'A'+combo,fold,False)
if __name__=='__main__':main()
