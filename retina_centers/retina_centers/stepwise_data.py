"""Image-only vessel channels, aligned augmentation and pixel-center ROI geometry."""
from collections import OrderedDict
import cv2,numpy as np,torch
from torch.utils.data import Dataset
from .detector import field_mask,read_image
from .thick_vessels import thick_vessel_field


def vessel_channels(rgb):
    mask=field_mask(rgb);ys,xs=np.nonzero(mask)
    radius=float(min(xs.max()-xs.min(),ys.max()-ys.min())/2)
    strength=thick_vessel_field(rgb[:,:,1].astype(np.float32)/255,mask,radius)['strength']
    density=cv2.GaussianBlur(strength,(0,0),max(1.,radius*.06))
    density=np.clip(density/max(float(np.percentile(density[mask],98)),1e-6),0,1);density[~mask]=0
    return np.stack([strength,density],-1).astype(np.float32)


def sample_patch(image,center,half_width,size=384):
    if half_width<=0 or size<2:raise ValueError('Invalid crop size')
    center=np.asarray(center,float);scale=2*float(half_width)/size
    yy,xx=np.mgrid[:size,:size].astype(np.float32)
    mx=(center[0]+(xx-(size-1)/2)*scale).astype(np.float32)
    my=(center[1]+(yy-(size-1)/2)*scale).astype(np.float32)
    patch=cv2.remap(image,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    return patch,dict(center=center.tolist(),pixel_scale=scale,size=size)


def to_patch(point,geometry):
    return (np.asarray(point,float)-geometry['center'])/geometry['pixel_scale']+(geometry['size']-1)/2


def from_patch(point,geometry):
    return (np.asarray(point,float)-(geometry['size']-1)/2)*geometry['pixel_scale']+geometry['center']


def augment(image,points,extras=None):
    size=image.shape[0]
    for _ in range(10):
        matrix=cv2.getRotationMatrix2D(((size-1)/2,(size-1)/2),np.random.uniform(-12,12),np.random.uniform(.9,1.1))
        matrix[:,2]+=np.random.uniform(-.035,.035,2)*size
        transformed=np.c_[points,np.ones(len(points))]@matrix.T
        if np.all(transformed>=1) and np.all(transformed<size-1):break
    else:matrix=np.array([[1.,0.,0.],[0.,1.,0.]]);transformed=points
    image=cv2.warpAffine(image,matrix,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    if extras is not None:extras=cv2.warpAffine(extras,matrix,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    if np.random.rand()<.5:
        image=image[:,::-1].copy();transformed[:,0]=size-1-transformed[:,0]
        if extras is not None:extras=extras[:,::-1].copy()
    gamma=np.random.uniform(.8,1.25);gain=np.random.uniform(.88,1.12,(1,1,3))
    image=np.clip((image.astype(np.float32)/255)**gamma*gain+np.random.uniform(-.035,.035),0,1)
    if np.random.rand()<.15:image=cv2.GaussianBlur(image,(5,5),np.random.uniform(.3,1.2))
    if extras is not None:image=np.concatenate([image,extras],-1)
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1),dtype=np.float32)),torch.from_numpy(transformed.astype(np.float32))


class GlobalImages(Dataset):
    def __init__(self,cache,indices,vessel=False):self.cache=cache;self.indices=indices;self.vessel=vessel
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        item=self.cache[self.indices[index]]
        return augment(item['image'].copy(),item['points'].copy(),item['vessels'].astype(np.float32) if self.vessel else None)


class LocalImages(Dataset):
    def __init__(self,cache,indices,coarse):self.cache=cache;self.indices=indices;self.coarse=coarse;self.images=OrderedDict()
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        item=self.cache[self.indices[index]];name=item['image_id']
        if name not in self.images:
            self.images[name]=cv2.cvtColor(read_image(item['image_path']),cv2.COLOR_BGR2RGB)
            while len(self.images)>4:self.images.popitem(last=False)
        self.images.move_to_end(name);image=self.images[name];radius=item['radius'];target=item['original_points'][0]
        half=np.random.uniform(.35,.45)*radius
        for _ in range(20):
            offset=np.random.uniform(-.28,.28,2)*radius;center=np.asarray(self.coarse[name])+offset
            if np.all(np.abs(target-center)<half*.93):break
        else:center=np.asarray(self.coarse[name])
        patch,geo=sample_patch(image,center,half,384)
        point=to_patch(target,geo)[None]
        if np.any(point<0) or np.any(point>=384):raise ValueError('Training ROI does not cover its target')
        return augment(patch,point)
