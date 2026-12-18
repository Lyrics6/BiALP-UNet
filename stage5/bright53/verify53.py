"""Exploratory supplementary verifier, with folds grouped by photograph."""
from refine53 import *
def make_data53(r):
    rid=r['image_id']
    rng=np.random.default_rng(int(r['sha256'][:8],16))
    out=[[],[]]
    for g in GRIDS:
        _,masks,f=truth52(r,field44(rid),g)
        d=C53/rid
        with np.load(d/(g+'_detail.npz')) as z:
            y=(masks['EX']|masks['SE']).ravel()[z['idx']]
            x=z['x']
        for i,m in enumerate([~y,y]):
            pts=np.flatnonzero(m)
            limit=[12288,1536][i]
            if len(pts)>limit:pts=rng.choice(pts,limit,replace=False)
            out[i].append(x[pts])
    return [np.concatenate(t) for t in out]
class Verify53(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(59))
        self.register_buffer('scale',torch.ones(59))
        self.net=nn.Sequential(nn.Linear(59,64),nn.SiLU(),nn.Dropout(.1),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):
        return self.net(((x-self.center)/self.scale).clamp(-6,6)).flatten()
def trainv53(j,data,device):
    torch.manual_seed(5300+j)
    m=Verify53().to(device)
    neg,pos=[torch.tensor(np.concatenate([pair[i] for pair in data]),device=device,dtype=torch.float32) for i in (0,1)]
    s=torch.cat([pos,neg[::4]])
    m.center.copy_(s.mean(0)); m.scale.copy_(s.std(0).clamp(min=.01))
    print(j,len(neg),len(pos))
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1100,eta_min=.0002)
    def batch(a,n):return a[torch.randint(len(a),(n,),device=device)]
    y=torch.arange(2048,device=device)<512
    for i in range(1100):
        opt.zero_grad(set_to_none=True)
        logits=m(torch.cat((batch(pos,512),batch(neg,1536))))
        loss=F.binary_cross_entropy_with_logits(logits,y.float())
        loss.backward()
        opt.step();sched.step()
    assert torch.isfinite(loss)
    torch.save(m.state_dict(),V53/f'{j}.pt')
    return m.eval()
def loadv53(device):
    sig=get(V53/'done.json')
    assert sig['code']==sha(__file__) and sig['features']==sha(D53/'refine53.py')
    models=[]
    for j,digest in enumerate(sig['weights']):
        fp=V53/f'{j}.pt'
        assert sha(fp)==digest
        net=Verify53()
        net.load_state_dict(torch.load(fp,map_location='cpu',weights_only=True))
        models.append(net.to(device).eval())
    return models
@torch.inference_mode()
def verify_prob53(models,x,device):
    out=np.empty(len(x),np.int16)
    for i in range(0,len(x),65536):
        v=torch.as_tensor(x[i:i+65536],device=device,dtype=torch.float32)
        scores=torch.stack([m(v).sigmoid() for m in models]).mean(0)
        assert torch.isfinite(scores).all()
        out[i:i+len(v)]=(1000*scores).round().short().cpu().numpy()
    return out
def verify_all53():
    fx.prior.init()
    torch.set_num_threads(2)
    V53.mkdir(exist_ok=True)
    rows=ordered45()
    cfg=check53()
    folds=get(D52/'protocol.json')['heldout']
    assert sorted(sum(folds,[]))==sorted(cfg['dev']) and all(len(q)==20 for q in folds)
    dev=rows[:80]
    assert [r['image_id'] for r in dev]==cfg['dev']
    device='cuda'
    if not (V53/'done.json').exists():
        with ThreadPoolExecutor(3) as pool:data=dict(zip(cfg['dev'],pool.map(make_data53,dev)))
        for j,fold in enumerate(folds):
            trainv53(j,[v for rid,v in data.items() if rid not in fold],device)
        lock(V53/'done.json',dict(code=sha(__file__),features=sha(D53/'refine53.py'),selection=sha(R53/'selection.json'),folds=folds,weights=[sha(V53/f'{j}.pt') for j in range(4)]))
    models=loadv53(device)
    assert get(V53/'done.json')['folds']==folds
    for i,r in enumerate(rows,1):
        rid=r['image_id']
        use=[m for m,h in zip(models,folds) if rid in h] if i<=80 else models
        assert len(use)==(1 if i<=80 else 4)
        d=C53/rid
        meta=get(d/'details.json')
        ready=dict(model=sha(V53/'done.json'),data=sha(d/'details.json'))
        for g in GRIDS:
            fp=d/(g+'_detail.npz')
            assert sha(fp)==meta[g]
            with np.load(fp) as z:score=verify_prob53(use,z['x'],device)
            dest=d/(g+'_check.npy')
            np.save(dest,score)
            ready[g]=sha(dest)
        save(d/'verified.json',ready)
        if i%40==0:print('predict',i)
    print('done')
if __name__=='__main__':verify_all53()
