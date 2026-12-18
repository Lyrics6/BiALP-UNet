"""Pixelwise trust for a fixed set of out-of-fold experts. One shared gate for all C arms."""
from signals43 import *
import copy
from torch import nn
from torch.nn import functional as F
SEED43=241243
N_STEPS=1400
SIZE=96
N_BATCH=16
ARMS=['feedback','A','B','C','AB','AC','BC','ABC']
METHODS=['base']+ARMS+['average','raw']
GATE=T/'gate'
def protocol():
    fb.freeze()
    lock(T/'design.json',dict(code={fn:sha(T/fn) for fn in ['experts43.py','signals43.py','gate43.py']},
        baseline=sha(FB/'design.json'),folds=sha(FB/'folds.json'),arms=ARMS,control=['base','average','raw'],
        experts=['native raw U-Net','first PCA-guided U-Net','same guided U-Net with both feedback contexts'],
        A='Protect vessels and repaired regions with a soft halo, move second-pass weight to first.',
        B='Limit positive feedback at large background/residual changes and sudden increases unsupported by original experts. Move suppressed weights to first.',
        C='Pixelwise normalized nonnegative weights across 3 responses. Learned on 299 OOF maps, only final expert weights change.',
        stats='Primary cutoff .70; additionally calibrate on previous 80 via Dice and match negative pixel rate of 960F. Assess previously reviewed DDR 44 and 40 separately, RFMiD normal 32. Paired photo bootstrap.',
        seed=SEED43,steps=N_STEPS,batch=N_BATCH,patch=SIZE))
def controls(ctx,s):
    # Native network grid. The existing segmentation remains intact even in protected regions.
    vessel=np.maximum(ctx[:,:,19].astype('f')*.90,ctx[:,:,20].astype('f'))/255.
    halo=cv2.GaussianBlur(cv2.dilate(vessel,np.ones((5,5),'uint8')),(0,0),2)
    a=np.clip(1-.97*np.maximum(vessel,halo),.03,1)
    # The two contexts share their RGB source. Residuals are encoded at four levels per intensity unit.
    delta=np.abs(ctx[:,:,15:18].astype('f')-ctx[:,:,8:11].astype('f')).max(2)/4.
    bg=np.abs(ctx[:,:,12:15].astype('f')-ctx[:,:,5:8].astype('f'))/np.array([1,1.7,2.6],'f')
    drift=np.maximum(delta,bg.max(2))
    change=cv2.GaussianBlur(drift,(0,0),1.2)
    jump=np.maximum(0,s[:,:,2]-np.maximum(s[:,:,0],s[:,:,1]))
    risk=(np.maximum(change-1,0)/4)**2+(jump/.105)**2
    b=np.clip(1/(1+risk),.04,1)
    return a,b
def combine(ctx,s,lambda_map=None):
    a,b=controls(ctx,s)
    raw,base,second=np.moveaxis(s,-1,0)
    out=dict(base=base,feedback=second,A=base+a*(second-base),B=base+b*(second-base),
        AB=base+a*b*(second-base),average=s.mean(2),raw=raw)
    if lambda_map is not None:
        assert np.allclose(lambda_map.sum(2),1,atol=2e-6) and lambda_map.min()>=0
        reference=base+lambda_map[:,:,0]*(raw-base)
        delta=lambda_map[:,:,2]*(second-base)
        out.update(C=reference+delta,AC=reference+a*delta,BC=reference+b*delta,ABC=reference+a*b*delta)
    return out,(a,b)
def layer(i,o,dilation=1):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=dilation,dilation=dilation,bias=False),nn.BatchNorm2d(o),nn.SiLU())
class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.early=nn.Sequential(layer(28,24),layer(24,24))
        self.deep=nn.Sequential(layer(24,32),layer(32,32,2),layer(32,32,3),layer(32,24))
        self.head=nn.Sequential(layer(48,24),nn.Conv2d(24,3,1))
    def forward(self,x,s):
        x=x.float()
        d=(x[:,12:15]-x[:,5:8]).abs()/8.
        z=torch.cat([(x[:,:19]-128)/36,x[:,19:22]/127.5-1,(s.float()-.5)*5,d],1).clamp(-5,5)
        h=self.early(z.contiguous(memory_format=torch.channels_last))
        context=self.deep(F.avg_pool2d(h,2))
        logits=self.head(torch.cat((h,F.interpolate(context,scale_factor=2,mode='bilinear',align_corners=False)),1)).float()
        return logits.softmax(1)
class Batches:
    def __init__(self,rows):
        self.arr=[]
        self.rng=np.random.default_rng(SEED43)
        self.coords=[[] for _ in range(5)]
        scores=get(T/'oof.json')
        features=get(T/'features.json')
        assert scores['code']==sha(T/'experts43.py') and features['code']==sha(T/'signals43.py')
        for i,r in enumerate(rows):
            rid=r['image_id']
            path=T/'oof'/rid
            meta=get(path/'stamp.json')
            assert sha(path/'stamp.json')==scores['archives'][rid]
            assert sha(path/'scores.npy')==meta['scores']
            ctx=T/'context'/rid/'features.npy'
            assert sha(ctx)==features['files'][rid]
            ypath=DATA/rid/'input.npy'
            assert sha(ypath)==get(ypath.parent/'stamp.json')['archive']
            x=np.load(ctx,mmap_mode='r')
            s=np.load(path/'scores.npy',mmap_mode='r')
            label=np.load(ypath)[:,:,5]
            self.arr.append((x,s,label))
            hi=s.max(2)
            valid=x[:,:,21]>127
            candidates=[(label&3)>0,(label&12)>0,(hi>.57)&(label==0),((s[:,:,2]-s[:,:,1])>.05)&(hi>.45)&(x[:,:,19]>20),valid]
            for j,mask in enumerate(candidates):
                co=np.flatnonzero(mask&valid)
                if co.size:self.coords[j].append((i,self.rng.choice(co,min(4096,len(co)),replace=False)))
        print('Samples',list(map(len,self.coords)),flush=True)
        assert all(self.coords)
    def batch(self):
        rng=self.rng
        x=np.empty((N_BATCH,SIZE,SIZE,22),np.uint8)
        s=np.empty((N_BATCH,SIZE,SIZE,3),'f')
        y=np.empty((N_BATCH,SIZE,SIZE),np.uint8)
        for i,g in enumerate([0]*4+[1]*4+[2]*4+[3]*2+[4]*2):
            pool=self.coords[g]
            j,coords=pool[rng.integers(len(pool))]
            row,col=divmod(int(rng.choice(coords)),960)
            a,b=np.clip([row,col]-rng.integers(20,SIZE-20,2),0,960-SIZE)
            crop=np.s_[a:a+SIZE,b:b+SIZE]
            flip=(slice(None,None,-1 if rng.integers(2) else 1),slice(None,None,-1 if rng.integers(2) else 1))
            transpose=rng.integers(2)
            for dest,src in zip([x,s,y],self.arr[j]):
                t=src[crop][flip]
                dest[i]=t.swapaxes(0,1) if transpose else t
        return (torch.from_numpy(arr).to('cuda').permute(0,3,1,2) for arr in (x,s,y[:,:,:,None]))
def objective(w,x,s,y):
    valid=(x[:,21:22]>127).float()
    y=(y>0).float()
    pred=(w*s).sum(1,keepdim=True)
    # Concentrate on pixels where the expert choice can alter the 0.70 decision.
    active=(s.amax(1,keepdim=True)>.42).float()*valid
    logit=18*(pred-.70)
    loss=F.binary_cross_entropy_with_logits(logit,y,reduction='none')
    reg=.5*((w[:,:,1:]-w[:,:,:-1]).abs().mean()+(w[:,:,:,1:]-w[:,:,:,:-1]).abs().mean())
    q=logit.sigmoid()*active
    dice=1-(2*(q*y).sum()+1)/((q+y*valid).sum()+1)
    return (loss*active).sum()/(active.sum()+1)+.75*dice+.025*reg
def train_gate():
    protocol()
    torch.set_num_threads(2)
    torch.manual_seed(SEED43)
    rows,bins=partition()
    recipe=dict(protocol=sha(T/'design.json'),features=sha(T/'features.json'),scores=sha(T/'oof.json'),ids=[r['image_id'] for r in rows])
    lock(GATE/'recipe.json',recipe)
    if (GATE/'complete.json').exists():
        assert sha(GATE/'net.pt')==get(GATE/'complete.json')['model']
        return
    loader=Batches(rows)
    net=SpatialGate().to('cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001,fused=True)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.0015,total_steps=N_STEPS,pct_start=.10,div_factor=12,final_div_factor=25)
    start=time.monotonic()
    hist=[];losses=[]
    for i in range(1,N_STEPS+1):
        x,s,y=loader.batch()
        opt.zero_grad(set_to_none=True)
        w=net(x,s)
        loss=objective(w,x,s,y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step()
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.025,1/i))
            for b,b1 in zip(ema.buffers(),net.buffers()):b.copy_(b1)
        losses.append(loss.detach())
        if i==10 or i%100==0:
            v=float(torch.stack(losses).mean())
            assert np.isfinite(v)
            losses=[]
            hist.append(dict(step=i,loss=v,seconds=round(time.monotonic()-start,1)))
            print(hist[-1],flush=True)
            save(GATE/'history.json',hist)
    torch.save(ema.state_dict(),GATE/'net.pt')
    lock(GATE/'complete.json',dict(model=sha(GATE/'net.pt'),recipe=sha(GATE/'recipe.json'),params=sum(p.numel() for p in ema.parameters())))
def model(device):
    meta=get(GATE/'complete.json')
    assert sha(GATE/'net.pt')==meta['model'] and sha(GATE/'recipe.json')==meta['recipe']
    assert get(GATE/'recipe.json')['protocol']==sha(T/'design.json')
    net=SpatialGate()
    net.load_state_dict(torch.load(GATE/'net.pt',map_location='cpu',weights_only=True))
    return net.to(device,memory_format=torch.channels_last).eval()
@torch.inference_mode()
def estimate(net,ctx,s,device):
    x,z=[torch.from_numpy(a.copy()).to(device).permute(2,0,1)[None] for a in (ctx,s)]
    w=(net(x,z)+net(x.flip(-1),z.flip(-1)).flip(-1))*.5
    return w[0].permute(1,2,0).cpu().numpy()
if __name__=='__main__':
    protocol()
    if 'plan' not in sys.argv:train_gate()
