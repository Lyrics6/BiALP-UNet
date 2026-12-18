"""Patch-trained U-Net. Input is the native photograph before vessel repair."""
import torch
from torch import nn
from torch.nn import functional as F
from data import *

class Block(nn.Sequential):
    def __init__(self,n,m):
        super().__init__(nn.Conv2d(n,m,3,padding=1,bias=False),nn.BatchNorm2d(m),nn.SiLU(inplace=True),
                         nn.Conv2d(m,m,3,padding=1,bias=False),nn.BatchNorm2d(m),nn.SiLU(inplace=True))
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths=[24,48,96,160,224]
        self.down=nn.ModuleList([Block(n,m) for n,m in zip([5]+widths,widths)])
        self.up=nn.ModuleList([Block(n+m,m) for n,m in reversed(list(zip(widths[1:],widths[:-1])))])
        self.head=nn.Conv2d(widths[0],5,1)
    def forward(self,x):
        saved=[]
        for i,layer in enumerate(self.down):
            x=layer(F.max_pool2d(x,2) if i else x)
            saved.append(x)
        for layer,z in zip(self.up,reversed(saved[:-1])):
            x=layer(torch.cat([F.interpolate(x,scale_factor=2,mode='nearest'),z],1))
        return self.head(x)

def normalize(x):
    return (x.float()-128)/36

def images_to_scores(net,x,device):
    with torch.inference_mode():
        batch=torch.from_numpy(x.copy()).permute(2,0,1).unsqueeze(0).to(device)
        inp=normalize(batch)
        pred=[]
        for dims in [(),(-1,)]:
            a=inp.flip(dims) if dims else inp
            logits=net(a.contiguous(memory_format=torch.channels_last)).float()
            v=torch.sigmoid(logits)
            pred.append(v.flip(dims) if dims else v)
        out=torch.stack(pred).mean(0)[0]
        # Fixed mix of the union head with the strongest four-class response.
        return (.65*out[0]+.35*out[1:].amax(0)).cpu().numpy()

def map_to_field(values,info,shape,matrix,f):
    w,h,dx,dy=info
    # PIL and OpenCV differ by a half-pixel convention.
    from PIL import Image
    W,H0=shape
    M=matrix@np.array([[W/w,0,0],[0,H0/h,0],[0,0,1.]])
    im=Image.fromarray(values[dy:dy+h,dx:dx+w].copy())
    out=im.transform((f.shape[1],f.shape[0]),Image.Transform.AFFINE,tuple(np.linalg.inv(M)[:2].ravel()),resample=Image.Resampling.BILINEAR)
    return np.asarray(out)[f]
def load_net(path,device):
    net=UNet()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.to(device,memory_format=torch.channels_last).eval()
