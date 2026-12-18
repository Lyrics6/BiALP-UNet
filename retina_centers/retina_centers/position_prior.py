"""Small, inspectable positional prior trained only on development annotations."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


MODEL_PATH=Path(__file__).with_name('models')/'fovea_position_v5.json'


def features(od_center,field_center,radius,side):
    ox,oy=od_center;cx,cy=field_center
    return np.array([1.,side*(cx-ox)/radius,(oy-cy)/radius],float)


def fit_position_model(x,y,ridge=2.):
    """Fit a regularized offset model. Caller controls the training split."""
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.ndim!=2 or x.shape[1]!=3 or y.shape!=(len(x),2) or len(x)<10:
        raise ValueError('Need at least 10 image feature/offset pairs')
    penalty=np.diag([0.,ridge,ridge])
    coeff=np.linalg.solve(x.T@x+penalty,x.T@y)
    residual=y-x@coeff
    covariance=residual.T@residual/max(len(x)-3,1)
    # Avoid an overconfident or singular prior on small/atypical training sets.
    eigen,rotation=np.linalg.eigh(covariance)
    covariance=(rotation*np.maximum(eigen,.045**2))@rotation.T
    return dict(coefficients=coeff.tolist(),covariance=covariance.tolist(),
                mean_offset=y.mean(0).tolist(),ridge=float(ridge),training_count=len(x),
                feature_min=x[:,1:].min(0).tolist(),feature_max=x[:,1:].max(0).tolist())


def load_position_model(path=MODEL_PATH):
    model=json.loads(Path(path).read_text(encoding='utf8'))
    for key,shape in [('coefficients',(3,2)),('covariance',(2,2))]:
        array=np.asarray(model[key],float)
        if array.shape!=shape or not np.isfinite(array).all():raise ValueError('Invalid position model')
    if np.linalg.eigvalsh(model['covariance']).min()<=0:raise ValueError('Position covariance must be positive definite')
    return model


def predict_offset(model,od_center,field_center,radius,side):
    x=features(od_center,field_center,radius,side)
    value=x@np.asarray(model['coefficients'])
    value[0]=np.clip(value[0],.5,1.4);value[1]=np.clip(value[1],-.4,.4)
    lo=np.asarray(model['feature_min'])-.15;hi=np.asarray(model['feature_max'])+.15
    supported=bool(np.all(x[1:]>=lo) and np.all(x[1:]<=hi))
    return value,supported


def fit_calibration_model(coarse_offsets,targets,ridge=.03):
    coarse_offsets=np.asarray(coarse_offsets,float);targets=np.asarray(targets,float)
    if coarse_offsets.shape!=targets.shape or coarse_offsets.ndim!=2 or coarse_offsets.shape[1]!=2 or len(targets)<10:
        raise ValueError('Need at least 10 coarse/target offset pairs')
    x=np.column_stack([np.ones(len(targets)),coarse_offsets-np.array([.9,.1])])
    coeff=np.linalg.solve(x.T@x+np.diag([0.,ridge,ridge]),x.T@(targets-coarse_offsets))
    return dict(coefficients=coeff.tolist(),feature_origin=[.9,.1],ridge=float(ridge),
                max_adjustment_radius_fraction=.15,training_count=len(targets))


def calibrate_point(model,coarse_point,od_center,radius,side):
    """Apply a bounded landmark-relative correction; no filenames/GT are inputs."""
    calibration=model['calibration'] if 'calibration' in model else model
    offset=np.array([side*(coarse_point[0]-od_center[0])/radius,(coarse_point[1]-od_center[1])/radius])
    x=np.r_[1.,offset-np.asarray(calibration['feature_origin'])]
    delta=x@np.asarray(calibration['coefficients'])
    limit=calibration['max_adjustment_radius_fraction']
    length=float(np.linalg.norm(delta))
    if length>limit:delta*=limit/length
    point=np.array(coarse_point)+radius*delta*np.array([side,1])
    return point.tolist(),dict(applied=True,coarse_offset=offset.tolist(),
                              correction_radius_fraction=delta.tolist(),movement_px=float(np.linalg.norm(point-coarse_point)))
