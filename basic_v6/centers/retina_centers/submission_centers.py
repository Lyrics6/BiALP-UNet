"""Frozen submission: source-only continued OD ensemble + best full RGB fovea."""
from pathlib import Path
import hashlib,json
import cv2,numpy as np,torch
from .detector import DetectionResult
from .neural_centers import validate_image,estimate_field
from .heatmap_model import FoveaHeatmapNet,probability_maps
from .heatmap_geometry import letterbox
from .heatmap_fusion import heatmap_point
from .heatmap_anatomy import regularize_heatmap

MODEL_DIR=Path(__file__).with_name('models')/'submission_centers_v1'


def decode_submission(fovea_maps,od_heat,geometry,radius,config):
    """Preserve the old fovea method's own neural OD anchor, independently of exported OD."""
    anchor=heatmap_point(fovea_maps[1],geometry)
    heat=regularize_heatmap(fovea_maps[0],geometry,anchor,radius,config['fovea_prior'],config['fovea_prior_strength'])
    return heatmap_point(od_heat,geometry),heatmap_point(heat,geometry),anchor,heat


class SubmissionCenterDetector:
    def __init__(self,model_dir=MODEL_DIR,device=None):
        folder=Path(model_dir);self.config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        signed={k:v for k,v in self.config.items() if k!='config_sha256_without_self'}
        if hashlib.sha256(json.dumps(signed,sort_keys=True).encode()).hexdigest()!=self.config.get('config_sha256_without_self'):
            raise ValueError('Submission configuration hash mismatch')
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'));self.models={}
        for name,record in self.config['weights'].items():
            path=folder/record['filename']
            if hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=record['sha256']:raise ValueError('Submission weight hash mismatch: '+name)
            state=torch.load(path,map_location='cpu',weights_only=True)
            model=FoveaHeatmapNet().to(self.device);model.load_state_dict(state['state_dict']);self.models[name]=model.eval()

    @torch.inference_mode()
    def detect(self,image,*,return_debug=False):
        validate_image(image);radius,low=estimate_field(image)
        rgb,geo=letterbox(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),512)
        # Exactly match the retained full RGB model's input arithmetic.
        inputs=torch.from_numpy((rgb.astype(np.float32)/255).transpose(2,0,1).copy()).unsqueeze(0).to(self.device)
        with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
            fv_maps=probability_maps(self.models['fovea'],inputs,flip=True)[0].cpu().numpy()
            od_maps=[probability_maps(self.models[name],inputs,flip=True)[0,1].cpu().numpy() for name in ['od_a','od_b']]
        od_heat=(od_maps[0]+od_maps[1])/2
        od,fv,anchor,heat=decode_submission(fv_maps,od_heat,geo,radius,self.config)
        reasons=['low_contrast'] if low else []
        result=DetectionResult(tuple(od),tuple(fv),.14*radius,2*radius,float(od_heat.max()),float(heat.max()),reasons,(image.shape[1],image.shape[0]))
        if return_debug:
            return result,dict(image=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),od_heatmap=od_heat,fovea_heatmap=heat,
                               localization=dict(method_version='submission_centers_v1',geometry=geo,
                                                 exported_od_source='control83_A_B_flip',fovea_source='expanded_full408_RGB_flip',
                                                 fovea_prior_od_center=anchor.tolist(),exported_od_center=od.tolist(),
                                                 fovea_prior_anchor='Internal OD from the retained fovea network; exported OD never replaces it',
                                                 fovea_prior_strength=self.config['fovea_prior_strength']))
        return result
