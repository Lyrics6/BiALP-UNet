"""Four-fold calibration models on 80 dev images. No labels from 44,40,32."""
from features45 import *
import hashlib,copy
SEED45=451213
STEPS45=1300
MODELS45=D45/'models'
def groups45():
    dev=ordered45()[:80]
    assert all(r['role']=='lesion_dev' for r in dev)
    assert [r['image_id'] for r in dev]==get(R44/'selection.json')['dev']
    groups={}
    for r in dev:
        rid=r['image_id']
        name=rid.removeprefix('DDR_')
        key=name.rsplit('-',1)[0] if name.count('-')>=2 else name
        groups.setdefault(key,[]).append(rid)
    bins=[[],[],[],[]]
    for k in sorted(groups,key=lambda k:(-len(groups[k]),hashlib.sha256(k.encode()).hexdigest())):
        min(bins,key=len).extend(groups[k])
    return bins
def design45():
    cfg=dict(arms=KEYS45,blocks=BLOCKS,seed=SEED45,steps=STEPS45,heldout=groups45(),source=sha(D45/'development.json'),
         code=sha(__file__),features=sha(D45/'features45.py'),base=sha(D44/'verification.json'),
         plan='Frozen upstream. 4-fold OOF calibration, one independent network per subset. Primary macro Dice with development mean non-lesion FPR <= matched_soft. Alternative unconstrained Dice. Select on OOF only. Compare 44 and 40, plus 32 normal separately.')
    lock(D45/'design.json',cfg)
    return cfg
class Heads45(nn.Module):
    def __init__(self):
        super().__init__()
        n=len(KEYS45)
        mask=torch.tensor([[float(k in arm) for k in BLOCKS] for arm in KEYS45])
        self.register_buffer('mask',mask.repeat_interleave(8,1)[:,None,:])
        self.register_buffer('offset',torch.tensor([0.,0.,0.,0.,0.,0.,0.,0.]*2+[.48,.2,.48,.48,.48,.56,.63,.77]*3))
        self.register_buffer('scale',torch.tensor([1.]*8+[1.8]*8+[3.]*24))
        self.w=nn.ParameterList()
        self.b=nn.ParameterList()
        for u,v in [(40,32),(32,16),(16,1)]:
            self.w.append(nn.Parameter(torch.randn(1,u,v).repeat(n,1,1)*(2/u)**.5))
            self.b.append(nn.Parameter(torch.zeros(n,1,v)))
    def forward(self,x):
        x=((x.float().reshape(-1,40)-self.offset)*self.scale).clamp(-5,5)
        z=x[None]*self.mask
        for j,(w,b) in enumerate(zip(self.w,self.b)):
            z=torch.baddbmm(b,z,w)
            if j<2:z=F.silu(z)
        return z[:,:,0]
def features45(rid):
    d=C45/rid
    meta=get(d/'stamp.json')
    assert meta['sig']['code']==sha(D45/'features45.py') and meta['array']==sha(d/'x.npy')
    return np.load(d/'x.npy')
def sample45(r):
    rid=r['image_id']
    assert r['role']=='lesion_dev'
    y,_=fx.prior.truth(r,field44(rid))
    x=features45(rid)
    rng=np.random.default_rng(int(r['sha256'][:8],16))
    # Draw uniformly within each class in each photo; no score from another branch steers sampling.
    return np.concatenate([x[rng.choice(np.flatnonzero(y),2048)],x[rng.choice(np.flatnonzero(~y),16384)]])
def load45(j,device):
    d=MODELS45/str(j)
    rec=get(d/'done.json')
    assert sha(d/'model.pt')==rec['model'] and rec['design']==sha(D45/'design.json')
    net=Heads45()
    net.load_state_dict(torch.load(d/'model.pt',map_location='cpu',weights_only=True))
    return net.eval().to(device)
def train45():
    fx.prior.init()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    cfg=design45()
    rows=ordered45()[:80]
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:bank=torch.from_numpy(np.stack(list(pool.map(sample45,rows)))).cuda()
    print('dev',bank.shape,[len(z) for z in cfg['heldout']])
    for j,held in enumerate(cfg['heldout']):
        d=MODELS45/str(j)
        d.mkdir(exist_ok=True,parents=True)
        train=[i for i,r in enumerate(rows) if r['image_id'] not in held]
        if (d/'done.json').exists():
            load45(j,'cuda')
            continue
        torch.manual_seed(SEED45+j)
        net=Heads45().cuda()
        ema=copy.deepcopy(net).eval().requires_grad_(False)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.002,fused=True)
        sch=torch.optim.lr_scheduler.OneCycleLR(opt,.007,total_steps=STEPS45,pct_start=.09,div_factor=10,final_div_factor=20)
        ix=torch.tensor(train,device='cuda')
        y=torch.cat([torch.ones(512),torch.zeros(1536)]).cuda()[None].expand(len(KEYS45),-1)
        history=[]
        for step in range(1,STEPS45+1):
            ids=ix[torch.randint(len(train),(2048,),device='cuda')]
            col=torch.cat([torch.randint(2048,(512,),device='cuda'),torch.randint(2048,18432,(1536,),device='cuda')])
            x=bank[ids,col]
            opt.zero_grad(set_to_none=True)
            z=net(x)
            loss=F.binary_cross_entropy_with_logits(z,y,reduction='none').mean(dim=1)
            loss.sum().backward()
            opt.step()
            sch.step()
            with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.025,1/step))
            if step%100==0:
                assert torch.isfinite(loss).all()
                history.append(dict(step=step,loss=loss.detach().tolist()))
        torch.save(ema.state_dict(),d/'model.pt')
        save(d/'done.json',dict(design=sha(D45/'design.json'),model=sha(d/'model.pt'),ids=[rows[i]['image_id'] for i in train],history=history))
        print(j,len(train),round(time.monotonic()-start,1))
if __name__=='__main__':train45()
