"""Geometry-aware learned heatmap and traditional-point fusion experiment."""
from __future__ import annotations
import cv2
import numpy as np
from .heatmap_geometry import network_to_original,original_to_network,decode_heatmaps

GROUPS={
    'a512':[('a',512,False)],
    'b512':[('b',512,False)],
    'ab512':[('a',512,False),('b',512,False)],
    'a_multiscale':[('a',512,False),('a',640,False)],
    'ab_multiscale':[('a',512,False),('b',512,False),('a',640,False),('b',640,False)],
    'ab_flip':[('a',512,False),('b',512,False),('a',512,True),('b',512,True)],
}


def align_heatmap(heat,source_geometry,target_geometry,target_shape=(256,256)):
    """Project probabilities through original pixels, including odd padding."""
    h,w=target_shape;yy,xx=np.mgrid[:h,:w]
    size=target_geometry['size']
    target=np.stack([(xx+.5)*size/w-.5,(yy+.5)*size/h-.5],axis=-1)
    original=network_to_original(target,target_geometry)
    source=original_to_network(original,source_geometry)
    sh,sw=heat.shape;ss=source_geometry['size']
    mx=((source[:,:,0]+.5)*sw/ss-.5).astype(np.float32)
    my=((source[:,:,1]+.5)*sh/ss-.5).astype(np.float32)
    out=cv2.remap(heat.astype(np.float32),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    return out/max(float(out.sum()),1e-20)


def heatmap_point(heat,geometry):
    point=network_to_original(decode_heatmaps(heat,geometry['size'])[0],geometry)
    w,h=geometry['original_size'];return np.clip(point,[0,0],[w-1,h-1])


def combine_point(neural,traditional,radius,member_points,recipe):
    neural=np.asarray(neural,float);traditional=np.asarray(traditional,float)
    points=np.asarray(member_points,float)
    spread=float(np.max(np.linalg.norm(points[:,None]-points[None,:],axis=-1))) if len(points)>1 else 0.
    disagreement=float(np.linalg.norm(neural-traditional))
    kind=recipe['kind'];weight=0.
    if kind=='fixed':weight=recipe['traditional_weight']
    elif kind=='uncertain':
        if spread>recipe['spread_fraction']*radius and disagreement>recipe['disagreement_fraction']*radius:
            weight=recipe['traditional_weight']
    elif kind!='neural':raise ValueError('Unknown fusion recipe')
    result=(1-weight)*neural+weight*traditional
    return result,dict(traditional_weight=weight,neural_traditional_distance_px=disagreement,member_spread_px=spread,
                       point_fusion_applied=weight>0)


RECIPES=[dict(name='neural_only',kind='neural')]+[
    dict(name=f'fixed_{weight}',kind='fixed',traditional_weight=weight) for weight in [.1,.25,.5]
]+[
    dict(name=f'uncertain_{weight}',kind='uncertain',traditional_weight=weight,
         spread_fraction=.05,disagreement_fraction=.10) for weight in [.5,1.]
]
