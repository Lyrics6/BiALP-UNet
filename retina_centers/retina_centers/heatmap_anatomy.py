"""Broad image-only anatomical regularization of a learned heatmap."""
import numpy as np
from .heatmap_geometry import network_to_original


def fit_anatomy(offsets):
    offsets=np.asarray(offsets,float)
    covariance=np.cov(offsets.T)
    values,vectors=np.linalg.eigh(covariance)
    covariance=(vectors*np.maximum(values,.15**2))@vectors.T
    return dict(mean=offsets.mean(0).tolist(),covariance=covariance.tolist(),minimum_sigma_radius=.15,
                training_count=len(offsets))


def regularize_heatmap(heat,geometry,od_center,radius,prior,strength):
    if strength==0:return heat
    h,w=heat.shape;yy,xx=np.mgrid[:h,:w];size=geometry['size']
    points=np.stack([(xx+.5)*size/w-.5,(yy+.5)*size/h-.5],axis=-1)
    points=network_to_original(points,geometry)
    side=1 if od_center[0]<geometry['original_size'][0]/2 else -1
    offset=(points-np.asarray(od_center))*[side,1]/radius
    delta=offset-np.asarray(prior['mean']);inverse=np.linalg.inv(prior['covariance'])
    log_prior=-.5*np.einsum('...i,ij,...j->...',delta,inverse,delta)
    score=np.log(np.maximum(heat,1e-30))+strength*log_prior
    result=np.exp(score-score.max());return result/result.sum()
