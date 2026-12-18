"""Multitask refiner: union and four auxiliary logits. Same-fold initialization only."""
from common64 import *
from train import Net,Block,lossfn,setup,BATCH,SIDE,nn,torch,copy,F
WEIGHTS=P/'models'
STEPS=580
SEED=64191
def model():
    net=Net(False)
    net.down[0][0]=nn.Conv2d(16,16,3,padding=1,bias=False)
    net.head=nn.Conv2d(16,5,1)
    return net.to('cuda',memory_format=torch.channels_last)
class Bank:
    def __init__(self):
        rec=get(P/'locations.json')
        assert rec['split']==sha(H/'split.json') and rec['source']==sha(P/'common64.py')
        self.loc=rec['loc']
        self.meta=get(H/'inputs.json')['meta']
        self.buf=torch.empty((len(FIT),512**2,20),device='cuda',dtype=torch.uint8)
        for i,r in enumerate(FIT):
            z=np.concatenate([image16(r)[0],np.load(P/'targets'/(r['key']+'.npy'))],2)
            self.buf[i].copy_(torch.from_numpy(z.reshape(-1,20)))
        self.buf=self.buf.view(-1,20)
    def coords(self,arm,fold,steps,seed):
        rng=random.Random(seed+fold)
        pools=[]
        for role in ('fit','TJ'):
            ids=[i for i,r in enumerate(FIT) if r['role']==role and r['fold']!=fold]
            assert len(ids)==(299 if role=='fit' else 48)
            cats=[[(i,self.loc[i][j]) for i in ids if self.loc[i][j]] for j in range(4)]
            cats+=[[(i,self.meta[i]['large'][j]) for i in ids if self.meta[i]['large'][j]] for j in range(2)]
            pools.append(cats+[[(i,None) for i in ids]])
        result=[];seen=set()
        for step in range(steps):
            for j,cat in enumerate([0,1,2,3,4,5,0,2,6,6,6,6]):
                i,loc=rng.choice(pools[int((j+step)%3==0)][cat])
                seen.add(i)
                cx,cy=rng.choice(loc) if loc else (rng.randrange(512),rng.randrange(512))
                x,y=[max(0,min(512-SIDE,v-rng.randrange(20,SIDE-20))) for v in [cx,cy]]
                dx,dy=rng.choice([-1,1]),rng.choice([-512,512])
                start=i*512**2+(y+(SIDE-1 if dy<0 else 0))*512+x+(SIDE-1 if dx<0 else 0)
                if rng.randrange(2):dx,dy=dy,dx
                result.append([start,dx,dy])
        assert not any(FIT[i]['fold']==fold for i in seen)
        assert len([i for i in seen if FIT[i]['role']=='TJ'])==48
        return torch.tensor(result,dtype=torch.long,device='cuda').view(steps,BATCH,3,1,1),sorted(FIT[i]['key'] for i in seen)
def one(bank,arm,fold):
    name=arm+'_'+str(fold)
    path=WEIGHTS/name;path.mkdir(exist_ok=True)
    parent=OUT/'models'/('BCD_'+str(fold))/'net.pt'
    assert sha(parent)==get(parent.parent/'done.json')['sha']
    seed=SEED
    steps=STEPS
    cfg=dict(arm=arm,fold=fold,parent=sha(parent),seed=seed,steps=steps,batch=BATCH,code=sha(Path(__file__)),data=sha(P/'locations.json'))
    lock(path/'config.json',cfg)
    if (path/'done.json').exists():
        assert get(path/'done.json')['sha']==sha(path/'net.pt')
        return
    torch.manual_seed(seed)
    net=model()
    state=torch.load(parent,map_location='cuda',weights_only=True)
    state['head.weight']=state['head.weight'].repeat(5,1,1,1)
    state['head.bias']=state['head.bias'].repeat(5)
    state['head.bias'][1:]-=.6
    net.load_state_dict(state)

    ema=copy.deepcopy(net).requires_grad_(False).eval()
    lr=torch.tensor(.0002,device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0002,fused=True,capturable=True)
    coord,seen=bank.coords(arm,fold,steps,seed)
    cx=torch.arange(SIDE,device='cuda').view(1,1,-1)
    cy=cx.transpose(1,2)
    static=coord[0].clone()
    schedule=torch.tensor([.0016*min(1,(i+3)/25)*(.10+.90*(1+math.cos(math.pi*i/steps))*.5) for i in range(steps)],device='cuda')
    src=list(net.parameters());dst=list(ema.parameters())
    def step():
        opt.zero_grad(set_to_none=True)
        idx=static[:,0]+cx*static[:,1]+cy*static[:,2]
        b=bank.buf[idx]
        v=(b[:,:,:,:16].float()-128)/48
        x=(v*(.8+.4*torch.rand(BATCH,1,1,1,device='cuda'))+.09*torch.randn(BATCH,1,1,16,device='cuda')+.025*torch.randn_like(v)).permute(0,3,1,2)
        y=b[:,:,:,16:].permute(0,3,1,2).float()/255
        with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x)
        loss=lossfn(z,torch.cat([y.amax(1,keepdim=True),y],1),True,True)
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
    for fold in range(1,6):one(bank,'multi',fold)

