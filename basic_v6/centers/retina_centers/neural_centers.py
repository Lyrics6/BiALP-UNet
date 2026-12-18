"""Image-only, two-head neural optic-disc and fovea localization."""
from pathlib import Path
import hashlib,json
import cv2,numpy as np,torch
from .detector import DetectionResult,field_mask
from .fused_fovea import FusedHeatmapCenterDetector
from .heatmap_model import probability_maps
from .heatmap_geometry import letterbox
from .heatmap_fusion import align_heatmap,heatmap_point
from .heatmap_anatomy import regularize_heatmap

MODEL_DIR=Path(__file__).with_name('models')/'neural_centers_v1'
METHOD_VERSION='neural_centers_v1'


def validate_image(image):
    if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8 or min(image.shape[:2])<64:
        raise ValueError('Expected a uint8 BGR image HxWx3, at least 64x64')


def estimate_field(image,max_dimension=768):
    """Same image-only FOV geometry as the traditional detector, without OD search."""
    validate_image(image)
    if max_dimension<256:raise ValueError('max_dimension must be at least 256')
    h,w=image.shape[:2];factor=min(1.,max_dimension/max(h,w))
    small=cv2.resize(image,(round(w*factor),round(h*factor)),interpolation=cv2.INTER_AREA)
    mask=field_mask(small);ys,xs=np.nonzero(mask)
    radius=min(xs.max()-xs.min(),ys.max()-ys.min())/2
    if radius<25:raise ValueError('Retinal field is too small to localize')
    radius=float(radius*(w/small.shape[1]+h/small.shape[0])/2)
    low_contrast=bool(np.std(small[:,:,1][mask].astype(np.float32)/255)<.045)
    return radius,low_contrast


@torch.inference_mode()
def predict_maps(views,models,members,device):
    """Return fused and individual K=2 heatmaps in the 512-pixel coordinate system."""
    geo=views[512][1];individual=[]
    for name,size,flip in members:
        box,g=views[size]
        batch=torch.from_numpy(box.transpose(2,0,1).copy()).unsqueeze(0).to(device).float()/255
        with torch.autocast(device.type,enabled=device.type=='cuda'):
            value=probability_maps(models[name],batch.flip(-1) if flip else batch)[0]
        if flip:value=value.flip(-1)
        value=value.cpu().numpy()
        individual.append(np.stack([align_heatmap(channel,g,geo) for channel in value]))
    return np.mean(individual,axis=0),individual


def spread(points):
    p=np.asarray(points,float)
    return float(np.linalg.norm(p[:,None]-p[None,:],axis=-1).max()) if len(p)>1 else 0.


def decode_centers(maps,individual,geometry,radius,config,low_contrast=False):
    """OD is decoded from channel 1; that prediction anchors the fovea prior."""
    if maps.ndim!=3 or maps.shape[0]!=2 or not np.isfinite(maps).all():raise ValueError('Expected two finite landmark heatmaps')
    od=heatmap_point(maps[1],geometry)
    fovea_heat=regularize_heatmap(maps[0],geometry,od,radius,config['prior'],config['prior_strength'])
    fovea=heatmap_point(fovea_heat,geometry)
    od_members=[heatmap_point(m[1],geometry).tolist() for m in individual]
    fovea_members=[heatmap_point(regularize_heatmap(m[0],geometry,od,radius,config['prior'],config['prior_strength']),geometry).tolist() for m in individual]
    reasons=['low_contrast'] if low_contrast else []
    od_spread=spread(od_members);fovea_spread=spread(fovea_members)
    if od_spread>config['review_spread_fraction_radius']*radius:reasons.append('neural_od_members_disagree')
    if fovea_spread>config['review_spread_fraction_radius']*radius:reasons.append('neural_fovea_members_disagree')
    # The network is point-supervised: it has no disc boundary prediction.
    # This compatibility scale is not a segmentation and never enters localization.
    od_radius=config['compatibility_od_radius_fraction_fov_radius']*radius
    result=DetectionResult(tuple(od),tuple(fovea),od_radius,2*radius,float(maps[1].max()),float(fovea_heat.max()),reasons,tuple(geometry['original_size']))
    detail=dict(method_version=METHOD_VERSION,optic_disc_method='neural_heatmap',fovea_method='neural_heatmap_with_neural_od_prior',
                geometry=geometry,od_member_points=od_members,fovea_member_points=fovea_members,
                od_member_spread_px=od_spread,fovea_member_spread_px=fovea_spread,
                raw_fovea_center=heatmap_point(maps[0],geometry).tolist(),prior_od_center=od.tolist(),
                prior_strength=config['prior_strength'],prior=config['prior'],
                od_radius_method='fixed compatibility scale from FOV; not a measured boundary; unused by localization',
                score_interpretation='Spatial heatmap scores and member spread are not calibrated correctness probabilities')
    return result,detail,fovea_heat


class NeuralCenterDetector:
    """Reuse the frozen two-network ensemble, exporting both neural landmarks."""
    def __init__(self,model_dir=MODEL_DIR,device=None,max_dimension=768):
        path=Path(model_dir);self.config=json.loads((path/'config.json').read_text(encoding='utf8'))
        signed={k:v for k,v in self.config.items() if k!='config_sha256_without_self'}
        if hashlib.sha256(json.dumps(signed,sort_keys=True).encode()).hexdigest()!=self.config.get('config_sha256_without_self'):
            raise ValueError('Neural-centers configuration hash mismatch')
        if max_dimension!=self.config['fov_max_dimension']:raise ValueError('FOV dimension must match the calibrated configuration')
        # Loading this ensemble does not run the traditional detector.
        ensemble=FusedHeatmapCenterDetector(model_dir=path.parent/'fovea_heatmap_fusion_v1',device=device)
        if ensemble.config['config_sha256_without_self']!=self.config['ensemble_configuration_hash']:
            raise ValueError('Neural-centers/ensemble configuration mismatch')
        if ensemble.config['training_ids']!=self.config['training_ids']:raise ValueError('Training IDs do not match')
        self.device=ensemble.device;self.models=ensemble.models;self.members=ensemble.config['members'];self.max_dimension=max_dimension

    def detect(self,image,*,return_debug=False):
        validate_image(image);radius,low_contrast=estimate_field(image,self.max_dimension)
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        views={size:letterbox(rgb,size) for size in {512}|{m[1] for m in self.members}}
        maps,individual=predict_maps(views,self.models,self.members,self.device)
        result,detail,fovea_heat=decode_centers(maps,individual,views[512][1],radius,self.config,low_contrast)
        if return_debug:
            return result,dict(image=cv2.cvtColor(views[512][0],cv2.COLOR_RGB2BGR),od_heatmap=maps[1],
                               fovea_heatmap=fovea_heat,raw_fovea_heatmap=maps[0],neural_localization=detail)
        return result
