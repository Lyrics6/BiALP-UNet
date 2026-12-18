"""Shared position calibration and original-resolution refinement stages."""
from __future__ import annotations

import numpy as np
from .position_prior import load_position_model,calibrate_point
from .fine_localization import refine_fovea


def postprocess_fovea(image,od_center,coarse_point,radius,side,method,model=None):
    point=list(map(float,coarse_point))
    metadata=dict(method=method,coarse_point=point.copy(),calibration_applied=False,
                  refinement_applied=False,calibration_movement_px=0.,refinement_movement_px=0.)
    debug={}
    if method not in {'learned','refine','combined'}:
        metadata['final_point']=point.copy();return point,metadata,debug
    if model is None:model=load_position_model()
    if method in {'learned','combined'}:
        point,calibration=calibrate_point(model,point,od_center,radius,side)
        h,w=image.shape[:2]
        bounded=np.clip(point,[0.,0.],[w-1.,h-1.]).tolist()
        calibration['clipped_to_image']=bounded!=point
        point=bounded
        metadata.update(calibration_applied=True,calibration=calibration,
                        calibration_movement_px=calibration['movement_px'])
    metadata['refinement_input_point']=point.copy()
    if method in {'refine','combined'}:
        blend=model['refinement_blend_learned'] if method=='combined' else model['refinement_blend_baseline']
        refined=refine_fovea(image,point,radius,blend=blend)
        point=refined['point']
        debug={key:refined[key] for key in ['patch','response'] if key in refined}
        metadata.update(refinement_applied=refined['applied'],
                        refinement_movement_px=refined['movement_px'],
                        refinement={k:v for k,v in refined.items() if k not in {'patch','response'}})
    h,w=image.shape[:2]
    point=np.clip(point,[0.,0.],[w-1.,h-1.]).tolist()
    metadata['final_point']=point.copy()
    return point,metadata,debug
