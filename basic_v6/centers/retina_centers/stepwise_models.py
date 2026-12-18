"""Controlled data/vessel/local models for the next localization experiment."""
import torch
from torch import nn
from torch.nn import functional as F
from .heatmap_model import FoveaHeatmapNet,ConvBlock,gaussian_targets


class VesselCenterNet(FoveaHeatmapNet):
    """RGB backbone plus an explicitly aligned two-channel vessel branch."""
    def __init__(self,pretrained=False):
        super().__init__(pretrained)
        self.vessel_branch=nn.Sequential(nn.Conv2d(2,16,3,stride=2,padding=1,bias=False),
                                         nn.GroupNorm(4,16),nn.ReLU(),ConvBlock(16,32),nn.Conv2d(32,64,1))
        nn.init.zeros_(self.vessel_branch[-1].weight);nn.init.zeros_(self.vessel_branch[-1].bias)

    def forward(self,inputs):
        if inputs.shape[1]!=5:raise ValueError('Vessel model expects RGB + vessel strength + vessel density')
        a=self.stem((inputs[:,:3]-self.mean)/self.std)+self.vessel_branch(inputs[:,3:])
        b=self.layer1(self.pool(a));c=self.layer2(b);d=self.layer3(c);e=self.layer4(d)
        cat=lambda x,y:torch.cat([F.interpolate(x,size=y.shape[-2:],mode='bilinear',align_corners=False),y],1)
        return self.output(self.up0(cat(self.up1(cat(self.up2(cat(self.up3(cat(e,d)),c)),b)),a)))

    def parameter_groups(self,encoder_lr=1e-4,decoder_lr=1e-3):
        encoder=[];decoder=[]
        for name,p in self.named_parameters():
            (decoder if name.startswith(('up','output','vessel_branch')) else encoder).append(p)
        return [{'params':encoder,'lr':encoder_lr},{'params':decoder,'lr':decoder_lr}]


class LocalFoveaNet(FoveaHeatmapNet):
    def __init__(self,pretrained=False):
        super().__init__(pretrained);self.output=nn.Conv2d(32,1,1)


def point_loss(logits,points,input_size):
    target=gaussian_targets(points,logits.shape[-1],input_size,4.)
    per_point=-(target.flatten(2)*F.log_softmax(logits.flatten(2).float(),dim=-1)).sum(-1)
    return per_point[:,0].mean() if logits.shape[1]==1 else (per_point[:,0]+.25*per_point[:,1]).mean()
