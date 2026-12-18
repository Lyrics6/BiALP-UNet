"""Source-preserving PCA evidence and conservative vessel filling.

Engineering revision, not a disease classifier or exact Chen2018 reproduction.
The normal PCA basis is frozen. Only normal calibration images set new scales.
"""
from pathlib import Path
import hashlib,json
import cv2,numpy as np
from scipy import ndimage as ndi
from threadpoolctl import threadpool_limits
from pca_extension import NormalPCA
from lesion_guard import blob_protection
from retinal_vessels.repair import fill_vessels

PARAMETERS=dict(highpass_sigma=8.,line_sigmas=[.8,1.3,2.1,3.3],line_attenuation=.75,
                boundary_margin=4,min_component_area=3,single_pixel_multiplier=2.,
                normal_quantile=.995,normal_review_quantile=.99,guard_threshold=.0010297904955223203)

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def _extend(a,valid):
    if not valid.any():raise ValueError('Empty analysis region')
    _,ix=ndi.distance_transform_edt(~valid,return_indices=True)
    out=a.copy();out[~valid]=a[tuple(ix[:,~valid])];return out

def line_confidence(rgb,fov):
    """Image-only dark elongated ridge confidence; never hard-exclude lesions."""
    g=rgb[:,:,1].astype(np.float32)
    lo,hi=np.percentile(g[fov],[1,99]);g=np.clip((g-lo)/max(float(hi-lo),1.),0,1)
    g=_extend(g,fov);line=np.zeros(fov.shape,np.float32)
    for s in PARAMETERS['line_sigmas']:
        xx=ndi.gaussian_filter(g,s,order=(0,2))*s*s
        yy=ndi.gaussian_filter(g,s,order=(2,0))*s*s
        xy=ndi.gaussian_filter(g,s,order=(1,1))*s*s
        d=np.sqrt((xx-yy)**2+4*xy*xy);a=(xx+yy-d)/2;b=(xx+yy+d)/2
        small=np.where(np.abs(a)<np.abs(b),a,b);large=np.where(np.abs(a)<np.abs(b),b,a)
        ratio=np.abs(small)/(np.abs(large)+1e-6)
        dark=ndi.gaussian_filter(g,2*s)-ndi.gaussian_filter(g,s)
        response=np.clip((.4-ratio)/.4,0,1)*np.clip(dark/.025,0,1)*np.clip(large/.008,0,1)
        line=np.maximum(line,np.where(large>0,response,0))
    line[~fov]=0
    return line

def conservative_fill(rgb,vessel_mask,fov,line=None):
    """Keep the old vessel prediction; revise only which pixels may be repaired."""
    line=line_confidence(rgb,fov) if line is None else line
    g=_extend(rgb[:,:,1].astype(np.float32),fov)
    bright=(g-ndi.gaussian_filter(g,3)>2.5)&fov
    protect=blob_protection(rgb,fov,PARAMETERS['guard_threshold'])|ndi.binary_dilation(bright,iterations=1)
    # No extra dilation: uncertain pixels remain observable in the source.
    repair=np.asarray(vessel_mask,bool)&fov&(line>.15)&~protect
    out=fill_vessels(rgb,repair,fov,dilation_radius=0)
    out.update(protection_mask=protect&fov,line_confidence=line)
    return out

def components(score,valid,threshold):
    binary=(score>threshold)&valid
    labels,n=ndi.label(binary,np.ones((3,3),bool))
    if not n:return binary
    ids=np.arange(n+1);sizes=np.bincount(labels.ravel())
    maxima=ndi.maximum(score,labels,ids)
    keep=(sizes>=PARAMETERS['min_component_area'])|(maxima>PARAMETERS['single_pixel_multiplier']*threshold)
    keep[0]=False
    return keep[labels]

class SourcePreservingPCA:
    def __init__(self,model_path,config_path=None):
        self.model_path=Path(model_path);self.pca=NormalPCA.load(self.model_path);self.config=None
        if config_path is not None:
            self.config=json.loads(Path(config_path).read_text(encoding='utf-8'))
            if self.config['pca_sha256']!=sha(self.model_path):raise ValueError('Wrong PCA basis for V5 calibration')
            if self.config['parameters']!=PARAMETERS:raise ValueError('V5 code and calibration parameters differ')

    def maps(self,source,fov,vessel_mask):
        if source.dtype!=np.uint8 or source.ndim!=3 or source.shape[2]!=3:raise ValueError('Expected uint8 RGB')
        fov=np.asarray(fov,bool);vessel_mask=np.asarray(vessel_mask,bool)
        if fov.shape!=source.shape[:2] or vessel_mask.shape!=fov.shape:raise ValueError('Mask shape mismatch')
        valid=fov&self.pca.roi&(ndi.distance_transform_edt(fov)>PARAMETERS['boundary_margin'])
        if valid.sum()<100:raise ValueError('Insufficient PCA analysis overlap')
        # Coefficients and background depend on SOURCE, never on a filled image.
        with threadpool_limits(limits=4):background,_=self.pca.reconstruct(source,fov)
        delta=source.astype(np.float32)-background
        full=np.sqrt(np.mean(delta**2,axis=2))
        extended=_extend(delta,valid)
        hp=extended-ndi.gaussian_filter(extended,(PARAMETERS['highpass_sigma'],PARAMETERS['highpass_sigma'],0))
        line=line_confidence(source,fov);weight=1-PARAMETERS['line_attenuation']*line
        local=np.sqrt(np.mean(hp**2,axis=2))*weight
        fill=conservative_fill(source,vessel_mask,fov,line)
        filled=np.sqrt(np.mean((fill['filled_rgb'].astype(np.float32)-background)**2,axis=2))*weight
        full*=weight
        for arr in [full,local,filled]:arr[~valid]=0
        return dict(background=background,source_residual=full,source_local_residual=local,
                    filled_residual=filled,valid_mask=valid,vessel_fraction=float(vessel_mask[fov].mean()),**fill)

    def calibrate(self,records,provenance):
        # records contain normal-calibration images only. No test labels used here.
        maps=[self.maps(rgb,fov,vessel) for rgb,fov,vessel in records]
        names=['source_residual','source_local_residual','filled_residual']
        scales={n:max(2.,float(np.quantile(np.concatenate([m[n][m['valid_mask']] for m in maps]),PARAMETERS['normal_quantile']))) for n in names}
        scores=[self._combine(m,scales) for m in maps]
        threshold=max(1.,float(np.quantile(np.concatenate([s[m['valid_mask']] for s,m in zip(scores,maps)]),PARAMETERS['normal_quantile'])))
        review_threshold=max(1e-6,float(np.quantile(np.concatenate([s[m['valid_mask']] for s,m in zip(scores,maps)]),PARAMETERS['normal_review_quantile'])))
        self.config=dict(version='v5_source_preserving',parameters=PARAMETERS,pca_sha256=sha(self.model_path),
                         scales=scales,threshold=threshold,review_threshold=review_threshold,normal_calibration_count=len(records),
                         provenance=provenance,scope='Exploratory engineering revision; normal-only thresholds; not a new blind clinical evaluation')
        return self.config

    @staticmethod
    def _combine(m,scales):
        source=m['source_local_residual']/scales['source_local_residual']
        # Reuse the OLD 2% sparse-vessel review criterion. This is a conservative
        # fallback for unsupported structure, not proof of normality or image quality.
        if m.get('vessel_fraction',1.)<.02:
            source=source.copy();source[~m['valid_mask']]=0;return source
        # The filled branch must also have evidence in the SOURCE observation.
        supported=np.minimum(m['filled_residual']/scales['filled_residual'],m['source_residual']/scales['source_residual'])
        score=np.maximum(source,supported);score[~m['valid_mask']]=0
        return score

    def predict(self,source,fov,vessel_mask):
        if self.config is None:raise ValueError('Normal calibration required')
        m=self.maps(source,fov,vessel_mask);score=self._combine(m,self.config['scales']);valid=m['valid_mask']
        threshold=1. if m['vessel_fraction']<.02 else self.config['threshold']
        binary=components(score,valid,threshold)
        review=components(score,valid,self.config['review_threshold'])
        source_only=components(m['source_local_residual']/self.config['scales']['source_local_residual'],valid,1.)
        values=score[valid];tail=max(1,int(np.ceil(.01*len(values))))
        return dict(**m,reconstruction=np.uint8(np.clip(m['background'],0,255)),score=score,
                    anomaly_mask=binary,review_candidate_mask=review,source_only_mask=source_only,candidate_mask=(score>threshold)&valid,
                    image_score=float(np.partition(values,len(values)-tail)[-tail:].mean()),coverage=float(valid.sum()/max(1,np.asarray(fov,bool).sum())),
                    threshold=threshold,review_threshold=self.config['review_threshold'],source_pixel_changes=0,
                    mode='source_only_sparse_structure_review' if m['vessel_fraction']<.02 else 'source_supported_dual',
                    interpretation='Source-supported anomaly candidates, not disease probabilities or predicted lesion types')

class TeamModuleV5:
    """Team entry point. Input/output coordinates and original vessel mask stay fixed."""
    def __init__(self,root=None):
        root=Path(root) if root else Path(__file__).resolve().parent
        from retinal_vessels.segmentation import VesselSegmenter
        self.vessels=VesselSegmenter(root/'models/vessel_ensemble.joblib',4)
        self.detector=SourcePreservingPCA(root/'extension_v1/models/normal_pca.npz',root/'v5_calibration.json')

    def process(self,rgb,fov_mask):
        vessel=self.vessels.predict(rgb,fov_mask)
        result=self.detector.predict(rgb,fov_mask,vessel['vessel_mask'])
        baseline=fill_vessels(rgb,vessel['vessel_mask'],np.asarray(fov_mask,bool))
        return dict(**result,vessel_mask=vessel['vessel_mask'],vessel_score=vessel['score'],
                    normalized_rgb=rgb.copy(),baseline_filled_rgb=baseline['filled_rgb'],baseline_repair_mask=baseline['repair_mask'])
