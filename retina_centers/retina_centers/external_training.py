"""Partial-label training for public point and mask-centroid annotations."""
import numpy as np,torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from .heatmap_model import gaussian_targets
from .stepwise_data import augment


def masked_point_loss(logits,points,valid,input_size=512):
    if valid.shape!=points.shape[:2] or logits.shape[1]!=points.shape[1]:raise ValueError('Label mask shape mismatch')
    target=gaussian_targets(points,logits.shape[-1],input_size)
    per_point=-(target.flatten(2)*F.log_softmax(logits.flatten(2).float(),dim=-1)).sum(-1)
    weights=logits.new_tensor([1.,.25])*valid
    # Match existing loss for fully labelled images. Missing labels contribute zero gradient.
    return (per_point*weights).sum()/logits.shape[0]


class MixedImages(Dataset):
    def __init__(self,cache,schedule):self.cache=cache;self.schedule=schedule
    def __len__(self):return len(self.schedule)
    def __getitem__(self,index):
        item=self.cache[self.schedule[index]];points=item['points'].copy();valid=np.asarray(item['valid'],bool)
        # Invalid placeholders must not constrain the augmentation rejection test.
        if not valid.all():points[~valid]=points[valid][0] if valid.any() else 255.5
        image,points=augment(item['image'].copy(),points)
        return image,points,torch.from_numpy(valid.copy())
