"""Optional image-only blob protection for exploratory vessel inpainting."""
import cv2,numpy as np
from scipy import ndimage as ndi

def blob_protection_score(rgb,fov):
    green=rgb[:,:,1].astype(np.float32);lo,hi=np.percentile(green[fov],[1,99]);g=np.clip((green-lo)/max(float(hi-lo),1e-6),0,1)
    _,ix=ndi.distance_transform_edt(~fov,return_indices=True);g[~fov]=g[tuple(ix[:,~fov])]
    strength=np.zeros(fov.shape,np.float32)
    for sigma in [1.3,2.5,4.0]:
        smooth=ndi.gaussian_filter(g,sigma);background=ndi.gaussian_filter(g,2*sigma)
        xx=ndi.gaussian_filter(g,sigma,order=(0,2))*sigma**2;yy=ndi.gaussian_filter(g,sigma,order=(2,0))*sigma**2;xy=ndi.gaussian_filter(g,sigma,order=(1,1))*sigma**2
        delta=np.sqrt((xx-yy)**2+4*xy**2);a=(xx+yy-delta)/2;b=(xx+yy+delta)/2
        choose=np.abs(a)<=np.abs(b);small=np.where(choose,a,b);large=np.where(choose,b,a)
        ratio=np.abs(small)/(np.abs(large)+1e-6);contrast=background-smooth
        dark=(contrast>.025)&(large>.008);bright=(contrast<-.025)&(large<-.008)
        seeds=(ratio>.5)&(dark|bright)&fov
        response=np.where(seeds,np.minimum(np.abs(small),np.abs(large))*np.abs(contrast),0).astype(np.float32)
        r=int(np.ceil(2*sigma));k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
        strength=np.maximum(strength,cv2.dilate(response,k))
    strength[~fov]=0
    return strength

def blob_protection(rgb,fov,threshold):
    return (blob_protection_score(rgb,fov)>threshold)&fov

def guarded_fill(rgb,vessel_mask,fov,fill_function,threshold):
    protect=blob_protection(rgb,fov,threshold)
    # Reuse the exact V2 dilation, then remove protected areas. Setting the
    # second call's dilation to zero ensures protected pixels cannot re-enter.
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3));repair=cv2.dilate(vessel_mask.astype(np.uint8),k).astype(bool)&fov&~protect
    result=fill_function(rgb,repair,fov,dilation_radius=0)
    return result,protect
