"""Optional PALM-trained two-center candidate. Original default is separate."""
from pathlib import Path
import hashlib,json
import cv2,numpy as np,torch
from .detector import DetectionResult
from .neural_centers import validate_image,estimate_field
from .heatmap_model import FoveaHeatmapNet,probability_maps
from .heatmap_geometry import letterbox
from .heatmap_fusion import heatmap_point
from .heatmap_anatomy import regularize_heatmap

MODEL_DIR=Path(__file__).with_name('models')/'external_palm_v1'


class ExternalCenterDetector:
    def __init__(self,model_dir=MODEL_DIR,device=None):
        folder=Path(model_dir);self.config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        signed={k:v for k,v in self.config.items() if k!='config_sha256_without_self'}
        if hashlib.sha256(json.dumps(signed,sort_keys=True).encode()).hexdigest()!=self.config.get('config_sha256_without_self'):raise ValueError('External model configuration hash mismatch')
        path=folder/'model.pt'
        if hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=self.config['weight_sha256']:raise ValueError('External model weight hash mismatch')
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['metadata']['protocol_sha256']!=self.config['training_protocol_sha256']:raise ValueError('Training provenance mismatch')
        self.model=FoveaHeatmapNet().to(self.device);self.model.load_state_dict(state['state_dict']);self.model.eval()

    @torch.inference_mode()
    def detect(self,image,*,return_debug=False):
        validate_image(image);fallback=False
        try:radius,low=estimate_field(image)
        except (ValueError,IndexError):radius,low=min(image.shape[:2])/2,True;fallback=True
        box,geo=letterbox(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),512)
        inputs=torch.from_numpy(box.transpose(2,0,1).copy()).unsqueeze(0).to(self.device).float()/255
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            maps=probability_maps(self.model,inputs,flip=True)[0].cpu().numpy()
        od=heatmap_point(maps[1],geo);heat=maps[0]
        if self.config['prior_strength']:
            heat=regularize_heatmap(heat,geo,od,radius,self.config['prior'],self.config['prior_strength'])
        fv=heatmap_point(heat,geo);reasons=['low_contrast'] if low else []
        if fallback:reasons.append('fov_short_side_fallback')
        result=DetectionResult(tuple(od),tuple(fv),radius*.14,radius*2,float(maps[1].max()),float(heat.max()),reasons,(image.shape[1],image.shape[0]))
        detail=dict(method_version='external_palm_v1',recipe=self.config['recipe'],prior_strength=self.config['prior_strength'],geometry=geo,
                    training_pool_counts=self.config['training_pool_counts'],fov_fallback=fallback,
                    od_radius_method='Compatibility scale, not measured segmentation; unused for localization',
                    interpretation='PALM-selected experimental candidate; IDRiD improvement has not been established')
        if return_debug:return result,dict(image=cv2.cvtColor(box,cv2.COLOR_RGB2BGR),od_heatmap=maps[1],fovea_heatmap=heat,localization=detail)
        return result
