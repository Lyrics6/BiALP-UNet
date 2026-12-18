"""Optional image-trained fovea inference; existing OD coordinates are retained."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import hashlib,json
import cv2
import numpy as np
import torch
from .detector import CenterDetector
from .heatmap_geometry import letterbox,network_to_original,decode_heatmaps
from .heatmap_model import FoveaHeatmapNet,probability_maps
from .fine_localization import refine_fovea
from .heatmap_anatomy import regularize_heatmap

MODEL_DIR=Path(__file__).with_name('models')/'fovea_heatmap_v1'
ANATOMY_PATH=MODEL_DIR.parent/'fovea_heatmap_anatomy_v1/config.json'


class HeatmapCenterDetector:
    """Image-only inference; the auxiliary neural OD is diagnostic, not exported."""
    def __init__(self,model_dir=MODEL_DIR,device=None,anatomy_path=None):
        path=Path(model_dir);self.config=json.loads((path/'config.json').read_text(encoding='utf8'))
        if hashlib.sha256((path/'model.pt').read_bytes()).hexdigest()!=self.config['model_sha256']:
            raise ValueError('Trained model hash does not match config')
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model=FoveaHeatmapNet(pretrained=False).to(self.device)
        state=torch.load(path/'model.pt',map_location='cpu',weights_only=True)
        for key in ['selected_epoch','flip_tta','refinement_blend','training_ids','input_size']:
            if state['config'][key]!=self.config[key]:raise ValueError('Checkpoint configuration mismatch: '+key)
        self.model.load_state_dict(state['state_dict']);self.model.eval()
        self.od_detector=CenterDetector(fovea_method='baseline')
        self.anatomy=None
        if anatomy_path is not None:
            self.anatomy=json.loads(Path(anatomy_path).read_text(encoding='utf8'))
            if self.anatomy['base_model_sha256']!=self.config['model_sha256']:raise ValueError('Anatomy/base model mismatch')
            self.config=dict(self.config,anatomical_prior=self.anatomy)

    @torch.inference_mode()
    def predict_fovea(self,image,*,fov_radius=None,refinement_blend=None,od_center=None):
        if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
            raise ValueError('Expected uint8 OpenCV BGR image')
        rgb,geometry=letterbox(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),self.config['input_size'])
        inputs=torch.from_numpy(rgb.transpose(2,0,1).copy()).unsqueeze(0).to(self.device).float()/255
        with torch.autocast(device_type=self.device.type,enabled=self.device.type=='cuda'):
            maps=probability_maps(self.model,inputs,flip=self.config['flip_tta'])[0].cpu().numpy()
        unconstrained=network_to_original(decode_heatmaps(maps,self.config['input_size']),geometry)[0]
        if self.anatomy is not None:
            if od_center is None or fov_radius is None:raise ValueError('Predicted OD and FOV radius required for anatomy')
            maps[0]=regularize_heatmap(maps[0],geometry,od_center,fov_radius,self.anatomy['prior'],self.anatomy['strength'])
        points=network_to_original(decode_heatmaps(maps,self.config['input_size']),geometry)
        h,w=image.shape[:2];clipped=np.clip(points,[0,0],[w-1,h-1])
        raw=clipped[0].tolist();blend=self.config['refinement_blend'] if refinement_blend is None else refinement_blend
        if blend>0 and fov_radius is None:raise ValueError('FOV radius required for local refinement')
        refined=refine_fovea(image,raw,fov_radius,blend=blend) if blend>0 else dict(point=raw,applied=False,movement_px=0.,reason='development_selected_raw_heatmap')
        point=np.clip(refined['point'],[0,0],[w-1,h-1]).tolist()
        detail=dict(raw_fovea_center=raw,final_fovea_center=point,auxiliary_od_center=clipped[1].tolist(),
                    unconstrained_fovea_center=np.clip(unconstrained,[0,0],[w-1,h-1]).tolist(),anatomy_applied=self.anatomy is not None,
                    refinement_applied=refined['applied'],refinement_blend=blend,refinement_movement_px=refined['movement_px'],
                    heatmap_peak=float(maps[0].max()),clipped_to_image=bool(np.any(points!=clipped)),
                    geometry=geometry,refinement={k:v for k,v in refined.items() if k not in ['patch','response']})
        return point,detail,dict(image=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),fovea_heatmap=maps[0],auxiliary_od_heatmap=maps[1])

    def detect(self,image,*,return_debug=False):
        base=self.od_detector.detect(image)
        point,detail,debug=self.predict_fovea(image,fov_radius=base.fov_diameter/2,od_center=base.od_center)
        reasons=[r for r in base.review_reasons if 'optic_disc' in r or 'thick_vessel' in r or r=='low_contrast']
        if detail['clipped_to_image']:reasons.append('neural_prediction_clipped_to_image')
        result=replace(base,fovea_center=tuple(point),fovea_score=detail['heatmap_peak'],review_reasons=reasons)
        debug['learned_localization']=detail
        return (result,debug) if return_debug else result
