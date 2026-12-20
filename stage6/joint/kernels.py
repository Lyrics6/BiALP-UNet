"""Inference kernels used in the frozen joint detector. No annotation or training-set dependencies."""
import cv2, numpy as np, math, torch
import torch.nn as nn
import torch.nn.functional as F
from train import Net, Block
from prepare import features
from fit64 import model as multi_model
KINDS=['HE','SE','EX','MA']

class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        c=[16,24,40,64,80]
        self.down=nn.ModuleList([Block(i,j) for i,j in zip([18]+c,c)])
        self.up=nn.ModuleList([Block(i+j,j) for i,j in zip(c[:0:-1],c[-2::-1])])
        self.head=nn.Conv2d(16,2,1)
    def forward(self,x):
        mem=[]
        for i,m in enumerate(self.down):
            x=m(F.avg_pool2d(x,2) if i else x)
            mem.append(x)
        for prev,m in zip(mem[-2::-1],self.up):
            x=m(torch.cat([prev,F.interpolate(x,scale_factor=2)],1))
        return self.head(x)

def assemble(z,net):
    x=(z[:,:,:,:8].float().permute(0,3,1,2)-128)/48
    with torch.autocast('cuda',dtype=torch.bfloat16):
        p=net(x).float().sigmoid()
        q=net(F.avg_pool2d(x,2)).float().sigmoid()
    m=torch.cat([p[:,:1],F.interpolate(q[:,:1],scale_factor=2,mode='bilinear',align_corners=False)],1)
    return torch.cat([z,(m.permute(0,2,3,1)*255).round().byte()],3)

C1_LEVELS={'Cstrict':(.74,.16,18),'C1':(.61,.080,32),'Cwide':(.49,.035,48)}

def c1(scores,heat,base):
    h,w=scores.shape[:2];H,W=base.shape
    den=cv2.resize(base.astype('f'),(w,h),interpolation=cv2.INTER_AREA)
    dist=cv2.distanceTransform(np.uint8(den<.035),cv2.DIST_L2,5)
    old=heat.astype('f')/255
    valid=cv2.erode(np.uint8(heat.max(2)>0),np.ones((7,7),'u1'))>0
    s=.64*scores[:,:,0]+.21*scores[:,:,1]+.15*old[:,:,1]
    # Reject isolated, narrow or weakly supported components. A connected predicted
    # contour may span low-confidence gaps in the old binary evidence.
    out={}
    for name,(threshold,support,reach) in C1_LEVELS.items():
        candidate=(s>=threshold)&valid&(dist<=reach)
        n,z,st,_=cv2.connectedComponentsWithStats(np.uint8(candidate),connectivity=8)
        size=st[:,4]
        def sums(m):return np.bincount(z.ravel(),weights=m.ravel(),minlength=n)
        accept=(size>=70)&(st[:,2]>=9)&(st[:,3]>=9)&(size>=.13*st[:,2]*st[:,3])
        accept&=(sums(den)>=np.maximum(6,size*support))&(sums(old[:,:,1])>=size*.26)
        accept&=sums((s>threshold+.055)&(den>.05))>=2
        accept[0]=False
        out[name]=cv2.resize(np.where(accept[z],s,0).astype('f'),(W,H))>=threshold
    return out

def describe_c1(x,a,v,box):
    l,t,w,h=box
    z=x[t:t+h,l:l+w].astype('f')
    prior=z[:,:,16:18]/255
    # Grid every 5 pixels, around weak and strong HE candidates.
    region=cv2.blur(prior.mean(2),(17,17))
    peaks=(region>.265)&v.astype(bool)
    yy,xx=np.where(peaks[2::5,2::5]);yy=5*yy+2;xx=5*xx+2
    # Color, local texture, PCA contrast and HE evidence, measured at nested scales.
    col=a.astype('f')
    rel=(z[:,:,3:16]-128)/64
    raw=np.concatenate([col,prior,rel[:,:,:3],rel[:,:,9:11]],axis=2)
    means=[];feat=[]
    fields=np.concatenate([v[:,:,None].astype('f'),raw,raw**2,(prior>.55).astype('f')],2)
    fields[:,:,1:]*=v[:,:,None]
    it=cv2.integral(fields,sdepth=cv2.CV_64F)
    for n in (7,17,29,49,85,131):
        rad=n//2
        y0,x0=np.maximum(0,yy-rad),np.maximum(0,xx-rad)
        y1,x1=np.minimum(h,yy+rad+1),np.minimum(w,xx+rad+1)
        sums=(it[y1,x1]-it[y1,x0]-it[y0,x1]+it[y0,x0])
        m=sums[:,1:]/np.maximum(1,sums[:,:1])
        avg=m[:,:10];sd=np.sqrt(np.maximum(0,m[:,10:20]-avg*avg))
        means.append(avg)
        feat.extend([sums[:,:1]/(n*n),avg[:,3:],sd,m[:,20:]])
    for i,j in [(0,2),(1,3),(2,4),(3,5),(1,5)]:
        delta=means[j]-means[i]
        feat.extend([delta[:,:5],delta[:,:3]/(means[j][:,:3]+12)])
    return np.stack([yy,xx],1),np.concatenate(feat,axis=1).astype('f')

def spatial(coords,prob,shape):
    # Map a five-pixel sampling grid to continuous probability support. Missing nodes are zero.
    a=np.zeros(tuple((shape+2)//5),'f')
    if len(prob):a[tuple((coords//5).T)]=prob
    return cv2.blur(a,(3,3),borderType=cv2.BORDER_CONSTANT)

def use_map(a,threshold,shape,rad=48):
    active=a>=threshold
    if not active.any():return np.zeros(tuple(shape),bool)
    y,x=np.where(active)
    m=np.zeros(tuple(shape),'u1')
    m[5*y+2,5*x+2]=1
    return cv2.distanceTransform(1-m,cv2.DIST_L2,5)<=rad

def describe(z,v,y,x):
    p=v.astype('f')
    raw=z.astype('f')-128
    col=raw[:,:,[0,1,2,4,5,7,8,9,12,13]]
    green=col[:,:,1]
    sx=cv2.Sobel(green,-1,1,0)/8;sy=cv2.Sobel(green,-1,0,1)/8
    t=np.stack([sx*sx,sy*sy,sx*sy],2)
    a=np.concatenate([p[:,:,None],col,col**2,t],2)*p[:,:,None]
    it=cv2.integral(a,sdepth=cv2.CV_64F)
    fields=[raw[y,x]];means=[]
    for n in (5,13,31,71):
        rad=n//2
        l=np.maximum(0,x-rad);u=np.maximum(0,y-rad)
        r=np.minimum(p.shape[1],x+rad+1);b=np.minimum(p.shape[0],y+rad+1)
        sums=it[b,r]-it[u,r]-it[b,l]+it[u,l]
        m=sums[:,1:]/np.maximum(1,sums[:,:1])
        avg=m[:,:10];sd=np.sqrt(np.maximum(0,m[:,10:20]-avg**2))
        xx,yy,xy=m[:,20:].T
        edge=np.sqrt((xx-yy)**2+4*xy**2)/(xx+yy+1)
        fields.extend([sums[:,:1]/n**2,avg,sd,edge[:,None],np.sqrt(np.maximum(0,xx+yy))[:,None]])
        means.append(avg)
    for i,j in [(0,1),(0,2),(0,3),(1,3)]:
        fields.append(means[i][:,:3]-means[j][:,:3])
    return np.concatenate(fields,1).astype('f')

CUTS=[(.53,.61,20),(.54,.65,12),(.68,.80,3),(.70,.82,2)]

def generate(feat,v,scores,heat):
    s=scores.astype('f')
    t=heat.astype('f')/255
    assert KINDS==['HE','SE','EX','MA'] and t.shape[:2]==s.shape[:2]==v.shape
    probs=t[:,:,1:].copy()
    probs[:,:,0]=.64*s[:,:,0]+.21*s[:,:,1]+.15*t[:,:,1]
    valid=cv2.erode(v.astype('u1'),np.ones((7,7),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    out=[];counts=[]
    for j,(cut,peak,size) in enumerate(CUTS):
        score=probs[:,:,j]
        n,z,st,_=cv2.connectedComponentsWithStats(np.uint8((score>=cut)&valid),connectivity=8)
        good=(st[:,4]>=size)&(np.bincount(z[score>=peak],minlength=n)>0)
        if j<2:
            good&=(st[:,2]>=3)&(st[:,3]>=3)&(st[:,4]>=.10*st[:,2]*st[:,3])
        good[0]=False
        out.append(good[z])
        counts.append(int(good.sum()))
    c=np.stack(out,2)
    return feat,v,c,counts

LEVELS={'core':(0,0),'relax':(1,0),'guard':(0,1),'both':(1,1),
        'cautious':(.65,1.25),'sensitive':(1.25,.75)}

def clip(x):return np.clip(x,0.,1.)

def dist(m):
    return cv2.distanceTransform(np.uint8(m),cv2.DIST_L2,5)

def geometry(z,valid,centers,shape):
    h,w=valid.shape
    coords=centers*np.array([w/shape[1],h/shape[0]])
    d=np.clip(np.linalg.norm(coords[0]-coords[1]),97,215)
    y,x=np.ogrid[:h,:w]
    def radius(p):return (np.hypot(y-p[1],x-p[0])/d).astype('f')
    edge=dist(np.pad(valid,1))[1:-1,1:-1]
    rim=clip((30-edge)/23)
    od=clip((.275-radius(coords[0]))/.135)
    mac=clip((.22-radius(coords[1]))/.16)
    # A thin dark line with consistent orientation is more likely a vessel.
    g=z[:,:,1]
    gx=cv2.Sobel(g,-1,1,0)/8;gy=cv2.Sobel(g,-1,0,1)/8
    xx,yy,xy=[cv2.blur(q,(9,9)) for q in (gx*gx,gy*gy,gx*gy)]
    coh=np.hypot(xx-yy,2*xy)/(xx+yy+2)
    vessel=clip((coh-.42)/.46)*clip((-z[:,:,3]-4)/34)
    low=clip(1-np.abs(z[:,:,4])/52)
    return rim,od,mac,vessel,low

def channel(i,c,local,heat,scan,z,risk,remote,prior):
    rim,od,mac,vessel,low=risk
    h=heat[:,:,1]
    n,labels,st,_=cv2.connectedComponentsWithStats(c.astype('u1'),connectivity=8)
    if n==1:return {v:np.zeros_like(c) for v in LEVELS},[]
    size=st[:,4]
    y,x=np.where(c);idx=labels[y,x]
    def means(a):return np.bincount(idx,weights=a[y,x],minlength=n)/np.maximum(1,size)
    def peaks(a):
        p=np.zeros(n,'f');np.maximum.at(p,idx,a[y,x]);return p
    radius=peaks(dist(c))
    thickness=clip((radius-2.5)/5.5)
    bulk=clip((np.sqrt(size)-5)/10)*thickness
    compact=clip((size/np.maximum(1,st[:,2]*st[:,3])-.13)/.32)
    quality=means(local)
    sparse=means(remote)
    edge=means(rim)
    agree=means(h)
    mass=means(scan)
    dark=means(clip((-z[:,:,5]+2)/39))
    low_c=means(low)
    pca=means(clip((z[:,:,12]+z[:,:,13]+5)/54))
    # Relax only substantial, dark or low contrast detections with independent support.
    support=clip((mass-.555)/.15)*.4+clip((agree-.25)/.32)*.3+clip((quality-.28)/.25)*.3
    trust=bulk*(.65+.35*compact)*(.60+.40*support)*(.66+.22*dark+.12*pca)
    trust=clip(trust*(1+.20*sparse+.15*low_c)) if i==0 else np.zeros(n)
    # Anatomical priors are soft. Low-confidence images and thin, edge-hugging candidates
    # require stronger support. No absolute penalty for a gap from prior predictions.
    weak_context=clip((.0016-prior)/.0014)
    narrow=(1-thickness)*(.35+.65*(1-compact))
    area_risk=.38*narrow+.70*edge+.35*weak_context+.45*clip((.43-quality)/.20)
    structure=np.maximum.reduce([rim,od,.68*vessel,.50*mac if i==0 else .15*mac])
    penalty=clip(.80*structure+area_risk[labels])
    trustmap=trust[labels]
    results={}
    for v,(relax,protect) in LEVELS.items():
        release=relax*trustmap
        guard=protect*penalty
        hi=.68-.20*release+.18*guard
        lo=.44-.16*release+.14*guard
        strong=c&(local>=hi)
        weak=c&(local>=lo)
        if i==0:
            strong&=h>=(.40-.16*release+.09*guard)
            weak&=h>=(.16-.08*release+.05*guard)
        ns,zz,stats,_=cv2.connectedComponentsWithStats(weak.astype('u1'),connectivity=8)
        hits=np.bincount(zz[strong],minlength=ns)
        ratio=.10-.055*release+.075*guard
        minsum=np.bincount(zz[weak],weights=ratio[weak],minlength=ns) if v!='core' else .10*stats[:,4]
        good=hits>=np.maximum([8,5,2][i],minsum)
        good[0]=False
        results[v]=good[zz]
    # Isolate one-way changes even if component merges affect core fractions.
    results['relax']|=results['core']
    results['guard']&=results['core']
    results['both']=(results['both']&results['relax'])|results['guard']
    results['cautious']&=results['both']
    results['sensitive']|=results['both']
    quantities=dict(area=size,radius=radius,relax=trust,protection=means(penalty),boundary=edge,remote=sparse,
        support=quality,low_contrast=low_c,dark=dark,pca=pca,he=agree,scan=mass,**{'kept_'+v:means(b)*size for v,b in results.items()})
    info=[dict(kind=KINDS[i],component=j,**{k:round(float(b[j]),5) for k,b in quantities.items()}) for j in range(1,n)]
    return results,info

def generate_maps(heat,base,delta,centers,valid,feat,c,local,scan):
    k='input'
    score=local.astype('f')/65535
    z=feat.astype('f')-128
    assert c.shape[:2]==scan.shape==valid.shape and not c[:,:,3].any()
    risk=geometry(z,valid,centers,base.shape)
    old=cv2.resize((base|delta).astype('f'),valid.shape[::-1],interpolation=cv2.INTER_AREA)
    remote=clip((dist(old<.01)-3)/25)
    prior=old.sum()/max(1,valid.sum())
    outputs={v:np.zeros_like(valid) for v in LEVELS}
    info=[]
    for i in range(3):
        masks,stats=channel(i,c[:,:,i],score[:,:,i],heat,scan,z,risk,remote,prior)
        for v,b in masks.items():outputs[v]|=b
        info.extend([dict(id=k,**q) for q in stats])
    outputs['A']=c.any(2)
    assert not (outputs['core']&~outputs['relax']).any()
    assert not (outputs['guard']&~outputs['core']).any()
    for b in outputs.values():assert not (b&~outputs['A']).any()
    return outputs,info

def variants(base,delta,centers,valid,feat,c,local_scores,scan,m,a):
    k='input'
    s=local_scores.astype('f')/65535
    z=feat.astype('f')-128
    h,w=valid.shape
    old=cv2.resize((base|delta).astype('f'),(w,h),interpolation=cv2.INTER_AREA)
    density=old.sum()/valid.sum()
    strength=float(a.max())
    rim,od,mac,line,low=geometry(z,valid,centers,base.shape)
    he=c[:,:,0];local=s[:,:,0]
    n,lab,st,_=cv2.connectedComponentsWithStats(he.astype('u1'),connectivity=8)
    size=st[:,4]
    y,x=np.where(he);idx=lab[y,x]
    def means(a):return np.bincount(idx,weights=a[y,x],minlength=n)/np.maximum(1,size)
    # Strong contextual support can allow low contrast HE cores. Very extensive
    # or poorly supported proposals keep stronger checks, including at the FOV edge.
    quality=means(local)
    total=he.sum()/valid.sum()
    prior=clip((strength-.30)/.30)
    present=clip((density-.001)/.009)
    context=.65*prior+.35*present
    confidence=context+.48*clip((quality-.40)/.25)-.44*clip((total-.05)/.1)-.65*clip((size/valid.sum()-.012)/.045)
    support=(quality>=.42)&(size>=40)
    noised=(density<.0015) | (strength<.30)
    # Outside the HE branch keep the old anatomy-aware guard.
    answer=m['guard'].copy()
    ordinary=(confidence>=.52)&support
    broad=(confidence>=.77)&support
    answer|=he&ordinary[lab]&m['cautious']
    answer|=he&broad[lab]&m['both']
    # Retain the original regional rule for supported islands which the soft
    # thresholds might split. Only if the image also has credible HE evidence.
    answer|=m['core']&he&ordinary[lab]
    if noised:answer&=(s.max(2)>=.64)
    # A large lesion can leave disconnected hints. Share evidence within a local
    # neighbourhood, not with distant detections on the same image.
    seed=(size>=25)&(quality>=.39)&(means(scan)>=.565)
    seed[0]=False
    near=seed[lab]
    expanded=cv2.dilate(np.uint8(near),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)))
    ng,zz=cv2.connectedComponents(expanded,connectivity=8)
    ids=np.flatnonzero(seed)
    grouping=np.zeros(n,'i4');grouping[idx]=zz[y,x]
    members=np.bincount(grouping[ids],minlength=ng)
    extent=np.bincount(grouping[ids],weights=size[ids],minlength=ng)
    group=(members>=2)&(extent>=180)&(extent<=.035*valid.sum())
    group[0]=False
    accepted=near&group[zz]&(od<.50)&(line<.87)
    accepted&=(local>=.36+.06*rim+.08*mac)
    if context<.60 or total>.10:accepted[:]=False
    # Optional higher-recall level retaining strong isolated coarse predictions.
    extra=he&(local>=.49+.11*rim+.10*line+.07*mac)&(od<.55)&ordinary[lab]
    if noised:extra[:]=False
    outputs=dict(context=answer,cluster=m['guard']|accepted,context_cluster=answer|accepted,context_more=answer|accepted|extra)
    for out in outputs.values():assert not (out&~m['A']).any()
    return outputs,dict(id=k,evidence=strength,density=float(density),signal=float(context),he_ratio=float(total),clusters=int(group.sum()),accepted=int(accepted.sum()))

def make_typed(heat,feat,c,scores,maps,ctx):
    mix=ctx['context_cluster']
    context=ctx['context']
    core=maps['core']
    guard=maps['guard']
    a=scores.astype('f')/65535
    z=feat.astype('f')-128
    black=c[:,:,0];local=a[:,:,0]
    t=heat[:,:,1].astype('f')/255
    # Reconstruct the original bright branch separately, avoiding cross-class leakage.
    bright=np.zeros_like(core)
    for i in (1,2):
        u=c[:,:,i];s=a[:,:,i]
        weak=u&(s>=.44);hi=u&(s>=.68)
        n,lab,st,_=cv2.connectedComponentsWithStats(weak.astype('u1'),connectivity=8)
        good=np.bincount(lab[hi],minlength=n)>=np.maximum([8,5,2][i],.10*st[:,4])
        good[0]=False
        bright|=good[lab]
    assert not (bright&~core).any()
    # Moderate soft thresholds depend on local darkness and HE, with high-score
    # evidence allowed to compensate for weak contrast. No dataset-specific branches.
    darkness=clip((-z[:,:,5]+5)/50)
    cred=.65*local+.20*t+.15*darkness
    extra=mix&~context
    def retain(cut):
        ok=black&(cred>=cut)
        # For grouped, very faint fragments require agreement around the candidate.
        partial=extra&(local>=cut-.06)&(t>=.4)
        accepted=(mix&ok)|partial
        return accepted
    dark=retain(.51)
    return bright|dark

class AnatomyNet(nn.Module):
    def __init__(self,arm,f):
        super().__init__()
        self.backbone=multi_model()
        self.compete='C' in arm
        if 'W' in arm or 'H' in arm:
            self.struct=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,4,1))
            nn.init.zeros_(self.struct[-1].weight)
            nn.init.zeros_(self.struct[-1].bias)
    def forward(self,x):
        net=self.backbone;z=x;mem=[];an=None
        for j,m in enumerate(net.down):
            z=m(F.avg_pool2d(z,2) if j else z)
            mem.append(z)
        for m,old in zip(net.up,mem[-2::-1]):
            z=m(torch.cat([F.interpolate(z,scale_factor=2),old],1))
        out=net.head(z).float()
        if hasattr(self,'struct'):
            an=self.struct(z).float()
            if self.compete:
                # Each lesion logit competes against the same normalized normal partition.
                out=out-(torch.logsumexp(an,1,keepdim=True)-math.log(4))
        return out,an

def crop(a):
    h,w=a.shape[:2]
    mask=np.uint8((a[:,:,0]>22)&(a[:,:,1]>10))
    n,lab,st,_=cv2.connectedComponentsWithStats(mask)
    x,y,u,v,_=st[1+st[1:,4].argmax()]
    return int(x),int(y),int(u),int(v)

def patch(a):
    zz,ok,(x,y,w,h)=features(a,1024)
    canvas=np.full((1024,1024,8),128,'u1')
    canvas[y:y+h,x:x+w]=zz
    return canvas,(x,y,w,h),ok

def net_for(arm):
    torch.manual_seed(1870)
    net=Net(False)
    net.head=nn.Conv2d(16,6 if arm=='semantic' else 2,1)
    return net.to('cuda',memory_format=torch.channels_last)

def planes(b):
    a=(b[:,:,:,:10].float()-128)/48
    p=b[:,:,:,10:11].float()/255
    q=b[:,:,:,11:12]
    kinds=torch.cat([(q==v).float() for v in (1,2,3,4)],3)
    return torch.cat([a,2*p-1,kinds,b[:,:,:,12:13].float()],3)

def quantize(out,valid):
    # Use a small safety margin around semantic lesion support before vetoing true detections.
    add=out[:,:,0];remove=cv2.erode(out[:,:,1],np.ones((3,3),'u2'))
    return np.stack([add,remove],2)*valid[:,:,None]

def make_input(p,b):
    an=b[:,:,:,1:2]
    lab=torch.cat([(an==i).float() for i in [1,2,3,4]],3)
    return torch.cat([p.float()/100-1,b[:,:,:,:1].float()/100-1,lab,(b[:,:,:,2:9].float()-128)/48],3).permute(0,3,1,2)

class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=Block(17,16)
        self.context=Block(16,24)
        self.fuse=nn.Sequential(nn.Conv2d(40,16,1),nn.SiLU(),nn.Conv2d(16,1,1))
    def forward(self,x):
        a=self.local(x)
        c=self.context(F.avg_pool2d(a,4))
        return self.fuse(torch.cat([a,F.interpolate(c,scale_factor=4,mode='bilinear',align_corners=False)],1))[:,0].float()

def sample(a,x,y,H,W):
    # Bilinear reprojection at the disagreement pixels only.
    xx=np.clip((x+.5)*a.shape[1]/W-.5,0,a.shape[1]-1)
    yy=np.clip((y+.5)*a.shape[0]/H-.5,0,a.shape[0]-1)
    l=xx.astype('i4');t=yy.astype('i4');b=np.minimum(t+1,a.shape[0]-1);r=np.minimum(l+1,a.shape[1]-1)
    u=(xx-l).astype('f');v=(yy-t).astype('f')
    return (a[t,l]*(1-u)+a[t,r]*u)*(1-v)+(a[b,l]*(1-u)+a[b,r]*u)*v
