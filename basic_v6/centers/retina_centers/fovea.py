"""Foveal appearance scoring with an optional vascular-arcade orientation."""
from __future__ import annotations

import cv2
import numpy as np


def _blur(image,sigma):
    return cv2.GaussianBlur(image,(0,0),max(.5,sigma))


def _normalize(image,mask):
    low,high=np.percentile(image[mask],[2,98])
    return np.clip((image-low)/max(float(high-low),1e-6),0,1).astype(np.float32)


def prepare_appearance(closed,interior,od_center,radius):
    yy,xx=np.mgrid[:closed.shape[0],:closed.shape[1]];ox,oy=od_center
    bright_excess=closed-_blur(closed,radius*.18)
    bright=(bright_excess>.07)&interior&((xx-ox)**2+(yy-oy)**2>(radius*.28)**2)
    k=max(5,round(radius*.025)*2+1)
    bright=cv2.dilate(np.uint8(bright),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    return dict(bright_regions=bright,coverage=_blur(bright.astype(np.float32),radius*.12),maps={})


def locate_fovea(closed,vessel_density,interior,od_center,radius,side,
                 arcade=None,blend=.5,strategy='rotate',appearance=None,
                 position_model=None,field_center=None,prior_scale=1.5,prior_strength=.40):
    """Return working-image location, maps and image-only diagnostic evidence."""
    h,w=closed.shape;ox,oy=od_center
    yy,xx=np.mgrid[:h,:w]
    weight=blend*arcade['confidence'] if arcade and arcade['accepted'] else 0.
    angle=np.radians(arcade['angle_degrees'])*weight if weight else 0.
    q=side*(xx-ox);t=yy-oy
    u=q*np.cos(angle)+t*np.sin(angle)
    v=-q*np.sin(angle)+t*np.cos(angle)
    expected_x=ox+side*radius*(.90*np.cos(angle)-.10*np.sin(angle))
    expected_y=oy+radius*(.90*np.sin(angle)+.10*np.cos(angle))
    learned=False
    if position_model is not None:
        from .position_prior import predict_offset
        offset,learned=predict_offset(position_model,od_center,field_center,radius,side)
        if learned:
            expected_x=ox+side*radius*offset[0]
            expected_y=oy+radius*offset[1]
    if strategy=='axis' and weight:
        expected_x=ox+side*radius*.90
        axis_y=arcade['axis_offset']+.90*np.tan(np.radians(arcade['angle_degrees']))
        expected_y=oy+radius*((1-weight)*.10+weight*axis_y)
    eu=side*(expected_x-ox)*np.cos(angle)+(expected_y-oy)*np.sin(angle)
    ev=-side*(expected_x-ox)*np.sin(angle)+(expected_y-oy)*np.cos(angle)
    if appearance is None:appearance=prepare_appearance(closed,interior,od_center,radius)
    bright_regions=appearance['bright_regions']
    prior=np.exp(-.5*(((u-eu)/(radius*.28))**2+((v-ev)/(radius*.20))**2))
    if learned:
        du=(side*(xx-expected_x))/radius;dv=(yy-expected_y)/radius
        covariance=np.asarray(position_model['covariance'])*prior_scale**2
        precision=np.linalg.inv(covariance)
        positional=np.exp(-.5*(precision[0,0]*du*du+2*precision[0,1]*du*dv+precision[1,1]*dv*dv))
        prior=.90*positional+.10*prior
    coverage=appearance['coverage']
    expected_brightness=float(coverage[int(np.clip(round(expected_y),0,h-1)),int(np.clip(round(expected_x),0,w-1))])
    obscured=expected_brightness>.08
    if obscured not in appearance['maps']:
        auxiliary=(cv2.inpaint(np.uint8(np.clip(closed,0,1)*255),bright_regions*255,max(3,radius*.04),cv2.INPAINT_TELEA).astype(np.float32)/255 if obscured else closed)
        smooth=_blur(auxiliary,radius*.065)
        darkness=_normalize(_blur(auxiliary,radius*.24)-smooth,interior)
        absolute=1-_normalize(smooth,interior)
        appearance['maps'][obscured]=(darkness,absolute)
    darkness,absolute=appearance['maps'][obscured]
    prior_weight=.65 if obscured else (prior_strength if learned else .30)
    response=(1-prior_weight)*(.686*darkness+.314*absolute)+prior_weight*prior-.12*vessel_density
    search=interior&(u>radius*.5)&(u<radius*1.4)&(np.abs(v)<radius*.5)
    if not search.any():raise ValueError('No valid temporal search region')
    response[~search]=-1
    fy,fx=np.unravel_index(np.argmax(response),response.shape)
    review=[]
    if prior[fy,fx]<.20:review.append('fovea_far_from_anatomical_prior')
    if darkness[fy,fx]<.25:review.append('weak_foveal_darkness')
    if expected_brightness>.08 or coverage[fy,fx]>.12:review.append('bright_regions_near_fovea')
    return dict(x=float(fx),y=float(fy),score=float(response[fy,fx]),review_reasons=review,
                response=response,prior=prior,bright_regions=bright_regions.astype(np.float32),
                expected_point=[float(expected_x),float(expected_y)],
                arcade_weight=float(weight),angle_used_degrees=float(np.degrees(angle)),
                learned_prior_applied=learned)
