from core65 import *
from train import torch,nn,F,setup
def network():
    modules=[]
    for i,d in enumerate([1,2,4,8,4,2,1]):
        modules.extend([nn.Conv2d(3 if not i else 24,24,3,dilation=d,padding=d),nn.SiLU()])
    return nn.Sequential(*modules,nn.Conv2d(24,1,1)).to('cuda',memory_format=torch.channels_last)
def inputs(x,b):
    return torch.cat([x[:,:1]*(1-b),x[:,1:],b],1).contiguous(memory_format=torch.channels_last)
def train():
    torch.manual_seed(6505)
    def read(r):
        assert sha(r['image_path'])==r['sha256']
        return reduced(decode(r['image_path'])[:,:,::-1])
    with ThreadPoolExecutor(4) as pool:
        bank=torch.tensor(np.stack(list(pool.map(read,NORMS))),device='cuda')
    net=network()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    for i in range(620):
        if i==510:opt.param_groups[0]['lr']=.0005
        x=bank[torch.randint(len(bank),(12,),device='cuda')]
        if i%2:x=x.flip(3)
        s=[8,12,16][i%3]
        b=F.interpolate((torch.rand(12,1,s,s,device='cuda')<.23).float(),size=128)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=net(inputs(x,b))
        w=b*x[:,1:]
        loss=((out.float()-x[:,:1]).abs()*w).sum()/w.sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%100==0:print(i,float(loss))
    torch.save(net.state_dict(),D/'repair.pt')
    dump(D/'normal.json',dict(fit=[r['sha256'] for r in NORMS],sha=sha(D/'repair.pt'),code=sha(__file__)))
@torch.inference_mode()
def repair(net,x):
    y=torch.arange(128,device='cuda')
    outs=[]
    for s in [8,16]:
        z=torch.zeros_like(x[:,:1])
        for shift in [0,s//2]:
            a=((y+shift)//s)%2
            pattern=a[:,None]*2+a[None,:]
            for i in range(4):
                b=(pattern==i).float()[None,None].expand(len(x),1,-1,-1)
                with torch.autocast('cuda',dtype=torch.bfloat16):q=net(inputs(x,b))
                z+=q*b*.5
        outs.append((z-x[:,:1])*x[:,1:])
    return torch.cat(outs,1).permute(0,2,3,1).cpu().numpy()
def load_repair():
    assert sha(D/'repair.pt')==get(D/'normal.json')['sha']
    net=network()
    net.load_state_dict(torch.load(D/'repair.pt',weights_only=True,map_location='cuda'))
    return net.eval()
if __name__=='__main__':
    setup()
    if not (D/'normal.json').exists():train()
    net=load_repair()
    folder=D/'residual';folder.mkdir(exist_ok=True)
    rows=TRAIN+TEST65[60:]
    assert len(rows)==591
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(rows),16):
            batch=rows[i:i+16]
            x=torch.tensor(np.stack(list(pool.map(lambda r:reduced(rgb(r)),batch))),device='cuda')
            for r,a in zip(batch,repair(net,x)):
                assert np.isfinite(a).all()
                np.save(folder/(r['key']+'.npy'),a.astype('f2'))
            if i%80==0:print('repair',i)

