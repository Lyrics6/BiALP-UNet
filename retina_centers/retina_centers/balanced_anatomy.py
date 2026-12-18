"""Soft bilateral anatomy: avoid inferring eye orientation from photo centering."""
import numpy as np
from .heatmap_geometry import network_to_original
from .heatmap_anatomy import regularize_heatmap


def fit_bilateral(groups,min_sigma=.2):
    """Equal source weight; fit only visible, training-only landmark pairs."""
    points=[];weights=[]
    for offsets in groups:
        q=np.asarray(offsets,float);q=q.copy();q[:,0]=abs(q[:,0])
        points.extend(q);weights.extend(np.full(len(q),1/(len(groups)*len(q))))
    q=np.asarray(points);weights=np.asarray(weights);mean=np.sum(q*weights[:,None],axis=0)
    delta=q-mean;cov=np.einsum('n,ni,nj->ij',weights,delta,delta)
    values,vectors=np.linalg.eigh(cov);cov=(vectors*np.maximum(values,min_sigma**2))@vectors.T
    return dict(mean=mean.tolist(),covariance=cov.tolist(),minimum_sigma_radius=min_sigma,
                training_counts=[len(g) for g in groups],source_weights='equal',orientation='equal left/right mixture, no frame-center decision')


def apply_prior(heat,geometry,od,radius,config):
    strength=config['strength'];kind=config['kind']
    if strength==0 or kind=='none':return heat
    if kind=='original':return regularize_heatmap(heat,geometry,od,radius,config['prior'],strength)
    if kind!='bilateral':raise ValueError('Unknown anatomy mode')
    h,w=heat.shape;yy,xx=np.mgrid[:h,:w];size=geometry['size']
    points=np.stack([(xx+.5)*size/w-.5,(yy+.5)*size/h-.5],axis=-1)
    points=network_to_original(points,geometry);offset=(points-np.asarray(od))/radius
    mu=np.asarray(config['prior']['mean']);inv=np.linalg.inv(config['prior']['covariance'])
    d1=offset-mu;d2=offset-mu*[-1,1]
    a=-.5*np.einsum('...i,ij,...j->...',d1,inv,d1);b=-.5*np.einsum('...i,ij,...j->...',d2,inv,d2)
    log_prior=np.logaddexp(a,b)-np.log(2.)
    log_score=np.log(np.maximum(heat,1e-30))+strength*log_prior
    result=np.exp(log_score-log_score.max());return result/result.sum()
