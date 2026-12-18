"""ResNet18 U-Net heatmap model; optional torch/torchvision dependency."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18,ResNet18_Weights


class ConvBlock(nn.Sequential):
    def __init__(self,inputs,outputs):
        super().__init__(nn.Conv2d(inputs,outputs,3,padding=1,bias=False),nn.GroupNorm(8,outputs),nn.ReLU(inplace=True),
                         nn.Conv2d(outputs,outputs,3,padding=1,bias=False),nn.GroupNorm(8,outputs),nn.ReLU(inplace=True))


class FoveaHeatmapNet(nn.Module):
    """Two point-supervised heatmaps: fovea and auxiliary optic disc, stride 2."""
    def __init__(self,pretrained=False):
        super().__init__()
        base=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem=nn.Sequential(base.conv1,base.bn1,base.relu)
        self.pool=base.maxpool
        self.layer1,self.layer2,self.layer3,self.layer4=base.layer1,base.layer2,base.layer3,base.layer4
        self.up3=ConvBlock(512+256,128)
        self.up2=ConvBlock(128+128,96)
        self.up1=ConvBlock(96+64,64)
        self.up0=ConvBlock(64+64,32)
        self.output=nn.Conv2d(32,2,1)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def train(self,mode=True):
        super().train(mode)
        # Tiny training folds cannot reliably estimate ImageNet BN moments.
        for block in [self.stem,self.layer1,self.layer2,self.layer3,self.layer4]:
            for m in block.modules():
                if isinstance(m,nn.BatchNorm2d):m.eval()
        return self

    def forward(self,x):
        x=(x-self.mean)/self.std
        a=self.stem(x);b=self.layer1(self.pool(a));c=self.layer2(b);d=self.layer3(c);e=self.layer4(d)
        cat=lambda x,skip:torch.cat([F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False),skip],dim=1)
        x=self.up3(cat(e,d));x=self.up2(cat(x,c));x=self.up1(cat(x,b));x=self.up0(cat(x,a))
        return self.output(x)

    def parameter_groups(self,encoder_lr=1e-4,decoder_lr=1e-3):
        encoder=[];decoder=[]
        for name,p in self.named_parameters():
            (decoder if name.startswith(('up','output')) else encoder).append(p)
        return [{'params':encoder,'lr':encoder_lr},{'params':decoder,'lr':decoder_lr}]


def gaussian_targets(points,output_size=256,input_size=512,sigma=4.):
    centers=(points+.5)*(output_size/input_size)-.5
    grid=torch.arange(output_size,device=points.device,dtype=points.dtype)
    dx=grid[None,None,None,:]-centers[:,:,0,None,None]
    dy=grid[None,None,:,None]-centers[:,:,1,None,None]
    target=torch.exp(-(dx.square()+dy.square())/(2*sigma*sigma))
    return target/target.sum((-2,-1),keepdim=True).clamp_min(1e-12)


def heatmap_loss(logits,points,input_size=512):
    target=gaussian_targets(points,logits.shape[-1],input_size)
    log_prob=F.log_softmax(logits.flatten(2).float(),dim=-1)
    per_point=-(target.flatten(2)*log_prob).sum(-1)
    return (per_point[:,0]+.25*per_point[:,1]).mean()


@torch.inference_mode()
def probability_maps(model,inputs,flip=False):
    out=model(inputs).float()
    probs=out.flatten(2).softmax(-1).reshape(out.shape)
    if flip:
        mirrored=model(inputs.flip(-1)).float()
        mirrored=mirrored.flatten(2).softmax(-1).reshape(mirrored.shape).flip(-1)
        probs=(probs+mirrored)/2
    return probs
