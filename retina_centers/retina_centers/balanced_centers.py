"""One image-only configuration selected to balance both sources and both landmarks."""
from pathlib import Path
import hashlib,json
import cv2,numpy as np,torch
from .detector import DetectionResult
from .neural_centers import validate_image,estimate_field
from .heatmap_model import FoveaHeatmapNet,probability_maps
from .heatmap_geometry import letterbox
from .heatmap_fusion import heatmap_point
from .balanced_anatomy import apply_prior

MODEL_DIR=Path(__file__).with_name('models')/'balanced_centers_v1'


class BalancedCenterDetector:
    def __init__(self,model_dir=MODEL_DIR,device=None):
        folder=Path(model_dir);self.config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        signed={k:v for k,v in self.config.items() if k!='config_sha256_without_self'}
        if hashlib.sha256(json.dumps(signed,sort_keys=True).encode()).hexdigest()!=self.config.get('config_sha256_without_self'):raise ValueError('Balanced config hash mismatch')
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'));self.models=[]
        for name,record in self.config['weights'].items():
            path=folder/record['filename']
            if hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=record['sha256']:raise ValueError('Balanced weight hash mismatch: '+name)
            model=FoveaHeatmapNet().to(self.device);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict']);self.models.append(model.eval())

    @torch.inference_mode()
    def detect(self,image,*,return_debug=False):
        validate_image(image);radius,low=estimate_field(image);box,geo=letterbox(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),512)
        batch=torch.from_numpy(box.transpose(2,0,1).copy()).unsqueeze(0).to(self.device).float()/255
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            maps=np.mean([probability_maps(model,batch,flip=True)[0].cpu().numpy() for model in self.models],axis=0)
        od=heatmap_point(maps[1],geo);heat=apply_prior(maps[0],geo,od,radius,self.config['postprocess']);fv=heatmap_point(heat,geo)
        result=DetectionResult(tuple(od),tuple(fv),radius*.14,radius*2,float(maps[1].max()),float(heat.max()),['low_contrast'] if low else [],(image.shape[1],image.shape[0]))
        if return_debug:return result,dict(image=cv2.cvtColor(box,cv2.COLOR_RGB2BGR),od_heatmap=maps[1],fovea_heatmap=heat,
                                           localization=dict(method_version='balanced_centers_v1',group=self.config['group'],postprocess=self.config['postprocess'],geometry=geo,
                                                             training_pool_counts=self.config['training_pool_counts'],
                                                             score_interpretation='Heatmap score is not a calibrated correctness probability'))
        return result
