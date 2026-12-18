"""Development-selected heatmap ensemble and conditional traditional fusion."""
from dataclasses import replace
from pathlib import Path
import hashlib,json
import cv2,numpy as np,torch
from .detector import CenterDetector
from .triple import TripleCenterDetector
from .heatmap_model import FoveaHeatmapNet,probability_maps
from .heatmap_geometry import letterbox
from .heatmap_anatomy import regularize_heatmap
from .heatmap_fusion import GROUPS,align_heatmap,heatmap_point,combine_point

MODEL_DIR=Path(__file__).with_name('models')/'fovea_heatmap_fusion_v1'


class FusedHeatmapCenterDetector:
    def __init__(self,model_dir=MODEL_DIR,device=None):
        folder=Path(model_dir);self.config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        signed={k:v for k,v in self.config.items() if k!='config_sha256_without_self'}
        if hashlib.sha256(json.dumps(signed,sort_keys=True).encode()).hexdigest()!=self.config.get('config_sha256_without_self'):
            raise ValueError('Fusion configuration hash mismatch')
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        assert self.config['members']==[list(v) for v in GROUPS[self.config['group']]]
        self.models={}
        for name in {m[0] for m in self.config['members']}:
            weight=(folder.parent/'fovea_heatmap_v1/model.pt') if name=='a' else folder/'model_b.pt'
            expected=self.config['base_model_sha256'] if name=='a' else self.config['model_b_sha256']
            if hashlib.sha256(weight.read_bytes()).hexdigest()!=expected:raise ValueError('Fusion checkpoint hash mismatch')
            m=FoveaHeatmapNet().to(self.device)
            checkpoint=torch.load(weight,map_location='cpu',weights_only=True)
            if checkpoint['config']['training_ids']!=self.config['training_ids']:raise ValueError('Training ID mismatch')
            m.load_state_dict(checkpoint['state_dict']);m.eval();self.models[name]=m
        self.base=(TripleCenterDetector() if self.config['point_recipe']['kind']!='neural'
                   else CenterDetector(fovea_method='baseline'))

    @torch.inference_mode()
    def predict_fovea(self,image,*,od_center,fov_radius,traditional_point=None):
        if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8 or min(image.shape[:2])<64:
            raise ValueError('Expected uint8 BGR image at least 64x64')
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);views={}
        for size in {512}|{m[1] for m in self.config['members']}:
            box,geometry=letterbox(rgb,size);views[size]=(box,geometry)
        geo=views[512][1];maps=[];points=[]
        for name,size,flip in self.config['members']:
            box,g=views[size];batch=torch.from_numpy(box.transpose(2,0,1).copy()).unsqueeze(0).to(self.device).float()/255
            with torch.autocast(self.device.type,enabled=self.device.type=='cuda'):
                heat=probability_maps(self.models[name],batch.flip(-1) if flip else batch)[0,0]
            if flip:heat=heat.flip(-1)
            aligned=align_heatmap(heat.cpu().numpy(),g,geo);maps.append(aligned)
            p=regularize_heatmap(aligned,geo,od_center,fov_radius,self.config['prior'],self.config['prior_strength'])
            points.append(heatmap_point(p,geo).tolist())
        combined=regularize_heatmap(np.mean(maps,axis=0),geo,od_center,fov_radius,self.config['prior'],self.config['prior_strength'])
        neural=heatmap_point(combined,geo)
        if traditional_point is None:
            if self.config['point_recipe']['kind']!='neural':raise ValueError('Traditional prediction required by selected recipe')
            traditional_point=neural
        final,details=combine_point(neural,traditional_point,fov_radius,points,self.config['point_recipe'])
        h,w=image.shape[:2];final=np.clip(final,[0,0],[w-1,h-1]).tolist()
        details.update(neural_point=neural.tolist(),traditional_point=list(map(float,traditional_point)),final_point=final,
                       members=self.config['members'],member_points=points,group=self.config['group'],
                       geometry=geo,heatmap_peak=float(combined.max()),recipe=self.config['point_recipe'])
        return final,details,dict(image=cv2.cvtColor(views[512][0],cv2.COLOR_RGB2BGR),heatmap=combined)

    def detect(self,image,*,return_debug=False):
        base=self.base.detect(image)
        point,details,debug=self.predict_fovea(image,od_center=base.od_center,fov_radius=base.fov_diameter/2,
                                              traditional_point=base.fovea_center)
        reasons=[r for r in base.review_reasons if 'optic_disc' in r or 'thick_vessel' in r or r=='low_contrast']
        if details['member_spread_px']>base.fov_diameter*.025:reasons.append('heatmap_members_disagree')
        result=replace(base,fovea_center=tuple(point),fovea_score=details['heatmap_peak'],review_reasons=reasons)
        debug['fusion']=details
        return (result,debug) if return_debug else result
