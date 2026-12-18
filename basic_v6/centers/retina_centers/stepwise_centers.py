"""Deployable image-only inference for the selected controlled experiment recipe."""
from pathlib import Path
import hashlib,json
import cv2,numpy as np,torch
from .detector import DetectionResult
from .neural_centers import validate_image,estimate_field
from .heatmap_model import FoveaHeatmapNet,probability_maps
from .stepwise_models import VesselCenterNet,LocalFoveaNet
from .stepwise_data import vessel_channels,sample_patch,from_patch
from .heatmap_geometry import letterbox,decode_heatmaps
from .heatmap_fusion import heatmap_point
from .heatmap_anatomy import regularize_heatmap

MODEL_DIR=Path(__file__).with_name('models')/'stepwise_v1'


class StepwiseCenterDetector:
    def __init__(self,model_dir=MODEL_DIR,device=None):
        path=Path(model_dir);self.config=json.loads((path/'config.json').read_text(encoding='utf8'))
        signed={k:v for k,v in self.config.items() if k!='config_sha256_without_self'}
        if hashlib.sha256(json.dumps(signed,sort_keys=True).encode()).hexdigest()!=self.config.get('config_sha256_without_self'):
            raise ValueError('Stepwise configuration hash mismatch')
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.vessel=self.config['global_stage']=='vessel'
        def weights(name,cls):
            weight=path/name
            if hashlib.sha256(weight.read_bytes()).hexdigest()!=self.config['weight_sha256'][name]:raise ValueError('Checkpoint hash mismatch')
            state=torch.load(weight,map_location='cpu',weights_only=True)
            if state['training_ids']!=self.config['training_ids']:raise ValueError('Checkpoint training IDs differ')
            if state['settings']!=self.config['settings']:raise ValueError('Checkpoint settings differ')
            model=cls().to(self.device);model.load_state_dict(state['state_dict']);return model.eval()
        self.global_model=weights('global_model.pt',VesselCenterNet if self.vessel else FoveaHeatmapNet)
        self.local_model=weights('local_model.pt',LocalFoveaNet) if self.config['local_blend']>0 else None

    @torch.inference_mode()
    def detect(self,image,*,return_debug=False):
        validate_image(image);radius,low=estimate_field(image)
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);box,geo=letterbox(rgb,512);inputs=box.astype(np.float32)/255
        if self.vessel:
            channels=vessel_channels(box).astype(np.float16).astype(np.float32)
            inputs=np.concatenate([inputs,channels],-1)
        batch=torch.from_numpy(inputs.transpose(2,0,1).copy()).unsqueeze(0).to(self.device)
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            maps=probability_maps(self.global_model,batch,flip=True)[0].cpu().numpy()
        od=heatmap_point(maps[1],geo)
        heat=regularize_heatmap(maps[0],geo,od,radius,self.config['prior'],self.config['prior_strength'])
        coarse=heatmap_point(heat,geo);final=coarse;patch_debug={};local=None
        if self.local_model is not None:
            patch,crop=sample_patch(rgb,coarse,radius*self.config['local_half_radius'],384)
            inputs=torch.from_numpy(patch.transpose(2,0,1).copy()).unsqueeze(0).to(self.device).float()/255
            with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
                local_heat=probability_maps(self.local_model,inputs,flip=True)[0,0].cpu().numpy()
            local=from_patch(decode_heatmaps(local_heat,384)[0],crop)
            h,w=image.shape[:2];local=np.clip(local,[0,0],[w-1,h-1])
            final=(1-self.config['local_blend'])*coarse+self.config['local_blend']*local
            patch_debug=dict(local_patch=cv2.cvtColor(patch,cv2.COLOR_RGB2BGR),local_heatmap=local_heat,crop_geometry=crop)
        reasons=['low_contrast'] if low else []
        if np.linalg.norm(final-coarse)>.15*radius:reasons.append('large_local_refinement_movement')
        result=DetectionResult(tuple(od),tuple(final),radius*.14,radius*2,float(maps[1].max()),float(heat.max()),reasons,(image.shape[1],image.shape[0]))
        details=dict(method_version='stepwise_v1',selected_recipe=self.config['selected_recipe'],global_stage=self.config['global_stage'],
                     raw_fovea_center=heatmap_point(maps[0],geo).tolist(),coarse_fovea_center=coarse.tolist(),
                     local_fovea_center=local.tolist() if local is not None else None,final_fovea_center=final.tolist(),
                     prior_od_center=od.tolist(),geometry=geo,local_blend=self.config['local_blend'],
                     score_interpretation='Heuristic spatial scores, not calibrated correctness probabilities',
                     od_radius_method='FOV compatibility scale, not measured segmentation; unused for localization')
        if return_debug:return result,dict(image=cv2.cvtColor(box,cv2.COLOR_RGB2BGR),od_heatmap=maps[1],fovea_heatmap=heat,
                                           localization=details,**patch_debug)
        return result
