"""Local U-Net. Fits only the 54 OD training pairs in the teacher archive."""
from pathlib import Path
import io,zipfile,hashlib,json,os
import numpy as np
import cv2
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
S=160
def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                         nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
class Disc(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(3,12);self.b=block(12,24);self.c=block(24,48);self.d=block(48,72)
        self.e=block(120,48);self.f=block(72,24);self.g=block(36,12);self.out=nn.Conv2d(12,1,1)
    def forward(self,x):
        def down(x):return F.max_pool2d(x,2)
        def up(x,y):return torch.cat((F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False),y),1)
        x=(x-x.mean((2,3),keepdim=True))/x.std((2,3),keepdim=True).clamp_min(.055)
        a=self.a(x);b=self.b(down(a));c=self.c(down(b));d=self.d(down(c))
        return self.out(self.g(up(self.f(up(self.e(up(d,c)),b)),a)))
def thumb(rgb):
    a=cv2.resize(rgb,(32,32),interpolation=cv2.INTER_AREA).astype('f')
    a=a-a.mean((0,1));return a.reshape(-1)/np.linalg.norm(a)
def data():
    z=zipfile.ZipFile(next(ROOT.glob('*视盘标注.zip')))
    names={Path(s).name:s for s in z.namelist()}
    imgs=[];trace=[];th=[]
    for i in range(1,55):
        key='IDRiD_%02d'%i
        raw=z.read(names[key+'.jpg']);lab=z.read(names[key+'_OD.tif'])
        im=np.array(Image.open(io.BytesIO(raw)).convert('RGB'))
        mask=(np.array(Image.open(io.BytesIO(lab)))>0).astype('uint8')
        assert mask.shape==im.shape[:2]
        x,y,w,h=cv2.boundingRect(mask);assert 200<max(w,h)<1100
        r=round(1.45*max(w,h));cx=x+w//2;cy=y+h//2
        box=(cx-r,cy-r,cx+r,cy+r)
        # Avoid interpreting labels as alpha in any interpolation of the photo.
        color=np.array(Image.fromarray(im).crop(box).resize((256,256),Image.Resampling.BILINEAR))
        gt=np.array(Image.fromarray(mask*255).crop(box).resize((256,256),Image.Resampling.BILINEAR))
        assert color[gt==0].max()>50
        imgs.append(np.concatenate([color,gt[:,:,None]],axis=2))
        th.append(thumb(im))
        trace.append(dict(key=key,photo=hashlib.sha256(raw).hexdigest(),mask=hashlib.sha256(lab).hexdigest(),box=[x,y,w,h]))
    assert len(set(r['photo'] for r in trace))==54
    (D/'training.json').write_text(json.dumps(trace,indent=1))
    np.save(D/'thumbs.npy',np.stack(th))
    return torch.from_numpy(np.stack(imgs)).cuda().permute(0,3,1,2).float()/255
def train():
    torch.manual_seed(651);torch.set_num_threads(3);cv2.setNumThreads(2)
    x=data();print('loaded',x.shape)
    net=Disc().to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    steps=800;bs=12
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0025,total_steps=steps,pct_start=.08)
    def uniform(*shape):return torch.rand(shape,device='cuda')*2-1
    for i in range(steps):
        a=x[torch.randint(len(x),(bs,),device='cuda')]
        theta=uniform(bs)*.55;co=theta.cos();si=theta.sin()
        s=.73+.21*uniform(bs);v=s*(1+.13*uniform(bs));q=uniform(bs).sign()*s
        mat=torch.stack((q*co,-v*si,.16*uniform(bs),q*si,v*co,.16*uniform(bs)),1).view(-1,2,3)
        crop=F.grid_sample(a,F.affine_grid(mat,(bs,4,S,S),align_corners=False),align_corners=False,padding_mode='reflection')
        img=crop[:,:3];y=crop[:,3:4]
        img=(img**(1+.28*uniform(bs,1,1,1))*(1+.22*uniform(bs,3,1,1))+.015*uniform(*img.shape)).clip(0,1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=net(img.contiguous(memory_format=torch.channels_last)).float()
        p=out.sigmoid();dice=(2*(p*y).sum((1,2,3))+1)/((p+y).sum((1,2,3))+1)
        loss=F.binary_cross_entropy_with_logits(out,y)+1-dice.mean()
        loss.backward();opt.step();sched.step()
        if (i+1)%100==0:print(i+1,round(loss.item(),4),round(dice.mean().item(),4))
    torch.save(net.cpu().state_dict(),D/'disc.pt')
if __name__=='__main__':train()
