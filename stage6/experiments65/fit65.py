from patches65 import *
from train import torch,nn,setup,F,Block,copy
MODELS=D/'models'
VARIANTS=['S','H','I','HI','HID','HIE','HIDE','HIF','HIDEF']
BATCH=16
STEPS=420
class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=Block(12,16)
        self.b=Block(16,24)
        self.c=Block(24,40)
        self.d=Block(64,24)
        self.e=Block(40,16)
        self.head=nn.Conv2d(16,2,1)
    def forward(self,x):
        a=self.a(x)
        b=self.b(F.avg_pool2d(a,2))
        c=self.c(F.avg_pool2d(b,2))
        d=self.d(torch.cat([b,F.interpolate(c,scale_factor=2)],1))
        return self.head(self.e(torch.cat([a,F.interpolate(d,scale_factor=2)],1)))
def gate65(arm):
    return torch.tensor([1.]*6+[float('D' in arm)]*3+[float('E' in arm)]*3,device='cuda')
def path_for(arm,fold):return MODELS/(arm+'_'+str(fold))
def net65():
    return Small().to('cuda',memory_format=torch.channels_last)
class Store:
    def __init__(self):
        rec=get(D/'patches.json')
        assert rec['code']==sha(D/'patches65.py') and rec['split']==sha(H/'split.json')
        self.rows=rec['rows'];self.patches=[]
        self.buf=torch.empty((sum(len(r['rows']) for r in self.rows),N*N,15),dtype=torch.uint8,device='cuda')
        for i,r in enumerate(self.rows):
            x=np.load(BANK/(r['key']+'.npy'))
            begin=len(self.patches)
            self.buf[begin:begin+len(x)].copy_(torch.from_numpy(x.reshape(-1,N*N,15)))
            self.patches.extend([(i,scale,cat) for scale,cat in r['rows']])
        self.buf=self.buf.view(-1,15)
    def plan(self,arm,fold):
        rng=random.Random(65002+fold)
        ids=[i for i,r in enumerate(self.rows) if r['fold']!=fold and (r['role']!='cal' or 'F' in arm and r['weak']>0)]
        roles={}
        for j,(i,scale,cat) in enumerate(self.patches):
            if i not in ids:continue
            role=self.rows[i]['role']
            for typ in ('all',cat):roles.setdefault((role,typ),[]).append(j)
        coords=[];seen=set()
        for step in range(STEPS):
            for j in range(BATCH):
                role='TJ' if j<6 else 'fit'
                cat='all'
                if 'I' in arm:cat={0:'hard',1:'small',2:'weak',6:'hard',7:'small',8:'small',9:'weak'}.get(j,'all')
                if 'F' in arm and j in [13,14]:role='cal';cat='weak' if j==13 else 'all'
                k=rng.choice(roles.get((role,cat),roles[role,'all']))
                seen.add(self.patches[k][0])
                dx=rng.choice([-1,1]);dy=rng.choice([-N,N])
                start=k*N*N+((N-1)*N if dy<0 else 0)+(N-1 if dx<0 else 0)
                if rng.randrange(2):dx,dy=dy,dx
                coords.append([start,dx,dy])
        assert not any(self.rows[i]['fold']==fold for i in seen)
        assert set(ids)==seen,(len(ids),len(seen))
        return torch.tensor(coords,device='cuda',dtype=torch.long).view(STEPS,BATCH,3,1,1),sorted(self.rows[i]['key'] for i in seen)
def train(bank,arm,fold):
    name=arm+'_'+str(fold)
    path=path_for(arm,fold);path.mkdir(exist_ok=True)
    cfg=dict(arm=arm,fold=fold,source=sha(__file__),steps=STEPS,patches=sha(D/'patches.json'))
    lock(path/'cfg.json',cfg)
    if (path/'done.json').exists():
        assert sha(path/'net.pt')==get(path/'done.json')['sha']
        return
    torch.manual_seed(65001+fold)
    net=net65()
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    lr=torch.tensor(.0001,device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0002,fused=True,capturable=True)
    coord,seen=bank.plan(arm,fold)
    gate=gate65(arm)
    steps=STEPS
    cx=torch.arange(N,device='cuda').view(1,1,-1);cy=cx.transpose(1,2)
    static=coord[0].clone()
    schedule=torch.tensor([.003*min(1,(i+4)/24)*(.09+.91*(1+math.cos(math.pi*i/steps))*.5) for i in range(steps)],device='cuda')
    src=list(net.parameters());dst=list(ema.parameters())
    def step():
        opt.zero_grad(set_to_none=True)
        idx=static[:,0]+cx*static[:,1]+cy*static[:,2]
        b=bank.buf[idx].float()
        x=(b[:,:,:,:12]-128)/48
        x=((x*(.8+.4*torch.rand(BATCH,1,1,1,device='cuda'))+.055*torch.randn(BATCH,1,1,12,device='cuda')+.02*torch.randn_like(x))*gate).permute(0,3,1,2)
        with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x)
        z=z.float().permute(0,2,3,1)
        y=b[:,:,:,12:14]/255
        p=z.sigmoid()
        wt=1+4*y
        if 'I' in arm:wt=wt*(1+4*b[:,:,:,14:]/255)
        focal=(F.binary_cross_entropy_with_logits(z,y,reduction='none')*(p-y).abs().square()*wt).mean((0,1,2))
        tp=(p*y).sum((0,1,2))
        tv=1-(tp+1)/(.35*p.sum((0,1,2))+.65*y.sum((0,1,2))+1)
        term=tv+12*focal
        loss=term[0]+(.65*term[1] if 'H' in arm else 0.)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(dst,src,.075)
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


if __name__=='__main__':
    setup()
    MODELS.mkdir(exist_ok=True)
    bank=Store()
    for arm in VARIANTS:
        for fold in range(1,6):train(bank,arm,fold)

