"""Matched 6.3 post-training from frozen 6.2 ABD. Input groups are masked for factorial ablation."""
from inputs63 import *
from train import Net,Block,lossfn,setup,BATCH,SIDE,nn,torch,copy,F
WEIGHTS=OUT/'models'
STEPS=160
SEED=63091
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
        rec=get(OUT/'features.json')
        assert rec['split']==sha(H/'split.json') and rec['source']==sha(OUT/'inputs63.py')
        self.detail=rec['meta']
        block=512**2+256**2
        aug=[i for i in self.ids if self.meta[i]['large'][0] or self.meta[i]['large'][1] or i%5==0]
        self.alternate={i:len(self.ids)+j for j,i in enumerate(aug)}
        self.buf=torch.empty((len(self.ids)+len(aug),block,18),device='cuda',dtype=torch.uint8)
        def store(i,a):
            t=cv2.resize(a,(256,256),interpolation=cv2.INTER_AREA)
            self.buf[i].copy_(torch.from_numpy(np.concatenate([a.reshape(-1,18),t.reshape(-1,18)])))
        for i in self.ids:
            key=self.rows[i]['key']
            a=np.load(CACHE/(key+'.npy'))
            z=np.concatenate([a[:,:,:8],np.load(DATA/(key+'.npy')),a[:,:,8:10]],axis=2)
            store(i,z)
            if i in self.alternate:
                z[:,:,:16]=np.load(DATA/(key+'_aug.npy'))
                store(self.alternate[i],z)
        self.buf=self.buf.view(-1,18)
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
        for cat in ['weak','negative']:
            pools[cat]=[(i,self.detail[i][cat]) for i in ids if self.detail[i][cat]]
        self.pools[key]=pools
        return pools
    def coords(self,arm,fold,steps,seed):
        rng=random.Random(seed)
        other=random.Random(6301)
        base=self.pool(self.base)
        extra=[i for i in self.T if self.rows[i]['fold']!=fold]
        mixed=self.pool(extra) if extra else None
        assert not extra or len(extra)==48
        result=[];seen=set()
        for step in range(steps):
            for j in range(BATCH):
                use_ext=mixed is not None and (step+j)%3==0
                pool=mixed if use_ext else base
                category=('large' if j<4 else 'centers',j%2) if j<8 else 'random'
                if 'D' in arm:
                    if j==0 and step%2==0 and pool['weak']:category='weak'
                    if j==9 and pool['negative']:category='negative'
                i,choices=rng.choice(pool[category])
                seen.add(i)
                if choices:cx,cy=rng.choice(choices)
                else:cx,cy=rng.randrange(512),rng.randrange(512)
                wide=((step+j//2)%2==1)
                side=256 if wide else 512
                def loc(p):
                    return min(max(round(p*side/512)-rng.randrange(24,105),0),side-SIDE)
                x,y=loc(cx),loc(cy)
                sx,sy=rng.choice([-1,1]),rng.choice([-1,1])
                if 'D' in arm and j<8 and i in self.alternate and other.random()<.42:i=self.alternate[i]
                start=i*(512**2+256**2)+(512**2 if wide else 0)+(y+(SIDE-1 if sy<0 else 0))*side+x+(SIDE-1 if sx<0 else 0)
                dx,dy=sx,sy*side
                if rng.randrange(2):dx,dy=dy,dx
                result.append([start,dx,dy])
        assert set(extra)==seen.intersection(self.T)
        return torch.tensor(result,dtype=torch.long,device='cuda').view(steps,BATCH,3,1,1),sorted(self.rows[i]['key'] for i in seen)
def model():
    net=Net(False)
    net.down[0][0]=nn.Conv2d(16,16,3,padding=1,bias=False)
    return net.to('cuda',memory_format=torch.channels_last)
def channels(arm):
    return [1.]*8+[float('B' in arm)]*4+[float('C' in arm)]*4
def one(bank,arm,fold):
    name=arm+'_'+str(fold)
    path=WEIGHTS/name;path.mkdir(exist_ok=True)
    parent=H/'models'/('ABD_'+str(fold))/'net.pt'
    assert sha(parent)==get(parent.parent/'done.json')['sha']
    seed=SEED
    steps=STEPS
    cfg=dict(arm=arm,fold=fold,parent=sha(parent),seed=seed,steps=steps,batch=BATCH,code=sha(Path(__file__)),data=sha(OUT/'features.json'))
    lock(path/'config.json',cfg)
    if (path/'done.json').exists():
        assert get(path/'done.json')['sha']==sha(path/'net.pt')
        return
    torch.manual_seed(seed)
    net=model()
    state=torch.load(parent,map_location='cuda',weights_only=True)
    state['down.0.0.weight']=F.pad(state['down.0.0.weight'],(0,0,0,0,0,8))
    net.load_state_dict(state)
    gate=torch.tensor(channels(arm),device='cuda').reshape(1,1,1,16)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    lr=torch.tensor(.0002,device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0002,fused=True,capturable=True)
    coord,seen=bank.coords(arm,fold,steps,seed)
    cx=torch.arange(SIDE,device='cuda').view(1,1,-1)
    cy=cx.transpose(1,2)
    static=coord[0].clone()
    schedule=torch.tensor([.00095*min(1,(i+3)/25)*(.10+.90*(1+math.cos(math.pi*i/steps))*.5) for i in range(steps)],device='cuda')
    src=list(net.parameters());dst=list(ema.parameters())
    def step():
        opt.zero_grad(set_to_none=True)
        idx=static[:,0]+cx*static[:,1]+cy*static[:,2]
        b=bank.buf[idx]
        v=(b[:,:,:,:16].float()-128)/48
        x=(v*(.8+.4*torch.rand(BATCH,1,1,1,device='cuda'))+.09*torch.randn(BATCH,1,1,16,device='cuda')+.025*torch.randn_like(v)).mul(gate).permute(0,3,1,2)
        y=b[:,:,:,16:].permute(0,3,1,2).float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x)
        loss=lossfn(z,y,True,False)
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

if __name__=='__main__':
    setup();WEIGHTS.mkdir(exist_ok=True)
    bank=Bank()
    print('ready',torch.cuda.memory_allocated())
    for arm in VAR:
        for fold in range(1,6):one(bank,arm,fold)

