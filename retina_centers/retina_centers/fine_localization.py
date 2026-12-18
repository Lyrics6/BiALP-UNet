"""Bounded, multiscale dark-blob refinement in an original-image crop."""
from __future__ import annotations

import cv2
import numpy as np


def _smooth(image,sigma):
    if sigma<=25:return cv2.GaussianBlur(image,(0,0),max(.5,sigma))
    scale=25/sigma
    small=cv2.resize(image,(max(16,round(image.shape[1]*scale)),max(16,round(image.shape[0]*scale))),interpolation=cv2.INTER_AREA)
    smoothed=cv2.GaussianBlur(small,(0,0),25)
    return cv2.resize(smoothed,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_LINEAR)


def refine_fovea(image,coarse_point,fov_radius,blend=.5):
    """Refine only when at least two spatial scales support an interior dark blob.

    Inputs and returned point use original-image x,y coordinates. Movement is
    bounded; weak contrast, edge extrema or scale disagreement cause fallback.
    """
    x,y=map(float,coarse_point);r=float(fov_radius);h,w=image.shape[:2]
    result=dict(point=[x,y],proposal=[x,y],applied=False,reason='insufficient_dark_blob_evidence',
                coarse_point=[x,y],proposals=[],movement_px=0.)
    if not (0<=x<w and 0<=y<h) or r<=0:raise ValueError('Invalid refinement geometry')
    half=round(r*.25)
    left,right=max(0,round(x)-half),min(w,round(x)+half+1)
    top,bottom=max(0,round(y)-half),min(h,round(y)+half+1)
    crop=image[top:bottom,left:right]
    if min(crop.shape[:2])<64:
        result['reason']='refinement_crop_too_small';return result
    factor=min(1.,768/max(crop.shape[:2]))
    patch=cv2.resize(crop,(round(crop.shape[1]*factor),round(crop.shape[0]*factor)),interpolation=cv2.INTER_AREA)
    sx,sy=crop.shape[1]/patch.shape[1],crop.shape[0]/patch.shape[0]
    rr=r/((sx+sy)/2)
    px,py=(x-left+.5)/sx-.5,(y-top+.5)/sy-.5
    yy,xx=np.mgrid[:patch.shape[0],:patch.shape[1]]
    d2=(xx-px)**2+(yy-py)**2
    search=d2<(rr*.075)**2
    green=patch[:,:,1].astype(np.float32)/255
    k=max(5,round(rr*.025)//2*2+1)
    closed=cv2.morphologyEx(green,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    background=_smooth(closed,rr*.13)
    anchor=np.exp(-.5*d2/(rr*.055)**2)
    last_response=np.zeros_like(green)
    for relative_sigma in [.025,.045,.065]:
        smooth=_smooth(closed,rr*relative_sigma)
        contrast=background-smooth
        low,high=np.percentile(contrast[search],[5,95])
        if high-low<.003:continue
        dark=np.clip((contrast-low)/(high-low),0,1)
        response=.65*dark+.35*anchor
        response[~search]=-1
        qy,qx=np.unravel_index(np.argmax(response),response.shape)
        last_response=response
        # A maximum at the search boundary is often just an illumination slope.
        if np.hypot(qx-px,qy-py)>rr*.0675:continue
        hxx=cv2.Sobel(smooth,cv2.CV_32F,2,0,ksize=3)
        hyy=cv2.Sobel(smooth,cv2.CV_32F,0,2,ksize=3)
        hxy=cv2.Sobel(smooth,cv2.CV_32F,1,1,ksize=3)
        a,b,c=float(hxx[qy,qx]),float(hyy[qy,qx]),float(hxy[qy,qx])
        root=np.hypot(a-b,2*c);small=(a+b-root)/2;large=(a+b+root)/2
        if small<=0 or small/max(large,1e-8)<.05:continue
        local=(xx-qx)**2+(yy-qy)**2<(rr*.015)**2
        weights=np.maximum(response-float(response[qy,qx])+.12,0)*local
        qx=float((weights*xx).sum()/max(weights.sum(),1e-8));qy=float((weights*yy).sum()/max(weights.sum(),1e-8))
        point=[left+(qx+.5)*sx-.5,top+(qy+.5)*sy-.5]
        result['proposals'].append(dict(point=point,sigma_fraction=relative_sigma,
                                        contrast_range=float(high-low),roundness=float(small/max(large,1e-8))))
    result.update(crop_bounds=[left,top,right,bottom],patch=patch,response=last_response,
                  patch_scale=[sx,sy])
    if len(result['proposals'])<2:return result
    points=np.asarray([p['point'] for p in result['proposals']])
    spread=float(np.max(np.linalg.norm(points[:,None]-points[None,:],axis=2)))
    if spread>r*.06:
        result['reason']='refinement_scale_disagreement';return result
    proposal=np.median(points,axis=0)
    point=(1-blend)*np.array([x,y])+blend*proposal
    result.update(point=point.tolist(),proposal=proposal.tolist(),applied=bool(blend>0),
                  reason='multiscale_dark_blob_consensus',movement_px=float(np.linalg.norm(point-[x,y])),spread_px=spread)
    return result
