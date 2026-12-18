"""Supervised hemorrhage discriminator for a frozen vessel/PCA pipeline.

This is a new label-trained model, separate from normal-only PCA.
Its score is not a calibrated clinical probability.
"""
from pathlib import Path
import cv2,joblib,numpy as np
from scipy import ndimage as ndi

FEATURE_VERSION='he_context_rgb_blob_tensor_v1'
cv2.setNumThreads(1)

def fov_for_he(rgb):
    mask=rgb.max(2)>20;labels,n=ndi.label(mask)
    if not n:raise ValueError('Empty fundus image')
    sizes=np.bincount(labels.ravel());sizes[0]=0;mask=ndi.binary_fill_holes(labels==sizes.argmax())
    return ndi.binary_erosion(mask,iterations=2)

def resized(rgb,fov,max_side):
    h,w=fov.shape;s=min(1.,max_side/max(h,w));shape=(max(1,round(w*s)),max(1,round(h*s)))
    return cv2.resize(rgb,shape,interpolation=cv2.INTER_AREA),cv2.resize(np.uint8(fov),shape,interpolation=cv2.INTER_NEAREST)>0

def features(rgb,fov):
    if rgb.dtype!=np.uint8 or fov.shape!=rgb.shape[:2] or fov.sum()<100:raise ValueError('Invalid source/FOV')
    raw=rgb.astype(np.float32)/255;green=raw[:,:,1];lo,hi=np.percentile(green[fov],[1,99])
    g=np.clip((green-lo)/max(float(hi-lo),.01),0,1)
    _,ix=ndi.distance_transform_edt(~fov,return_indices=True);g[~fov]=g[tuple(ix[:,~fov])]
    enh=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(np.uint8(np.round(g*255))).astype(np.float32)/255
    arrays=[];names=[]
    def add(name,a):arrays.append(np.asarray(a,np.float32));names.append(name)
    add('green_robust',g);add('green_clahe',enh)
    for i,n in enumerate(['red','green','blue']):add(n,raw[:,:,i])
    add('red_green_ratio',(raw[:,:,0]-raw[:,:,1])/(raw[:,:,0]+raw[:,:,1]+.02))
    add('green_blue_ratio',(raw[:,:,1]-raw[:,:,2])/(raw[:,:,1]+raw[:,:,2]+.02))
    add('red_minus_green',raw[:,:,0]-raw[:,:,1])
    for s in [1.,2.,4.,8.,16.,32.]:
        add('dark_g_'+str(s),ndi.gaussian_filter(g,s)-g)
        add('dark_enh_'+str(s),ndi.gaussian_filter(enh,s)-enh)
    for s in [2.,6.,12.]:
        mean=ndi.gaussian_filter(g,s);add('std_'+str(s),np.sqrt(np.maximum(0,ndi.gaussian_filter(g*g,s)-mean*mean)))
    for s in [.8,1.5,3.,6.]:
        xx=ndi.gaussian_filter(g,s,order=(0,2))*s*s;yy=ndi.gaussian_filter(g,s,order=(2,0))*s*s
        xy=ndi.gaussian_filter(g,s,order=(1,1))*s*s;d=np.sqrt((xx-yy)**2+4*xy*xy)
        a=(xx+yy-d)/2;b=(xx+yy+d)/2;small=np.where(np.abs(a)<np.abs(b),a,b);large=np.where(np.abs(a)<np.abs(b),b,a)
        add('hessian_small_'+str(s),small);add('hessian_large_'+str(s),large)
        ratio=np.clip(np.abs(small)/(np.abs(large)+1e-5),0,1);add('isotropy_'+str(s),ratio)
        add('dark_blob_'+str(s),np.where(large>0,np.minimum(np.maximum(small,0),large),0))
    dx=ndi.gaussian_filter(g,1.,order=(0,1));dy=ndi.gaussian_filter(g,1.,order=(1,0))
    for s in [4.,10.]:
        xx=ndi.gaussian_filter(dx*dx,s);yy=ndi.gaussian_filter(dy*dy,s);xy=ndi.gaussian_filter(dx*dy,s)
        add('tensor_coherence_'+str(s),np.sqrt((xx-yy)**2+4*xy*xy)/(xx+yy+1e-5))
    dark=(ndi.gaussian_filter(g,16)-g)>.035
    for width in [5,11,21,41]:add('dark_area_fraction_'+str(width),cv2.blur(dark.astype(np.float32),(width,width)))
    add('dark_region_radius',np.minimum(ndi.distance_transform_edt(dark),20)/20)
    add('fov_edge_distance',np.minimum(ndi.distance_transform_edt(fov),24)/24)
    return np.stack(arrays,axis=2),names

def clean_he(score,fov,threshold):
    binary=(score>=threshold)&fov;labels,n=ndi.label(binary,np.ones((3,3)))
    if not n:return binary
    sizes=np.bincount(labels.ravel());mx=ndi.maximum(score,labels,np.arange(n+1))
    keep=(sizes>=2)|(mx>=min(.99,threshold+.2));keep[0]=False
    return keep[labels]

class HemorrhageDiscriminator:
    def __init__(self,path):
        self.bundle=joblib.load(path)
        if self.bundle['feature_version']!=FEATURE_VERSION:raise ValueError('Wrong HE feature version')
        self.estimator=self.bundle['estimator'];self.estimator.n_jobs=4

    def predict_score(self,rgb,fov=None,max_side=1280):
        fov=fov_for_he(rgb) if fov is None else np.asarray(fov,bool)
        source,mask=resized(rgb,fov,max_side);x,names=features(source,mask)
        if names!=self.bundle['feature_names']:raise ValueError('HE feature order mismatch')
        score=np.zeros(mask.shape,np.float32);points=np.ascontiguousarray(x[mask]);parts=[]
        for j in range(0,len(points),65536):parts.append(self.estimator.predict_proba(points[j:j+65536])[:,1])
        score[mask]=np.concatenate(parts).astype(np.float32)
        if score.shape!=fov.shape:score=cv2.resize(score,(fov.shape[1],fov.shape[0]),interpolation=cv2.INTER_LINEAR)
        score[~fov]=0;return score

def project_native_score(score,matrix,canvas_shape,original_wh):
    """Map native score to frozen canvas using the ORIGINAL pixel coordinates."""
    from PIL import Image
    ow,oh=original_wh;original=cv2.resize(score,(ow,oh),interpolation=cv2.INTER_LINEAR)
    inv=np.linalg.inv(np.asarray(matrix,float))
    return np.asarray(Image.fromarray(original).transform((canvas_shape[1],canvas_shape[0]),Image.Transform.AFFINE,
        tuple(inv[:2].ravel()),resample=Image.Resampling.BILINEAR)).copy()
