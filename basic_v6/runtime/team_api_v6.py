"""HE-aware learned correction, source-preserving PCA, and explicit HE candidates."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy import ndimage as ndi
from retina_v5 import TeamModuleV5
from hemorrhage_v6 import HemorrhageDiscriminator,clean_he,fov_for_he,resized,project_native_score
from retinal_vessels.repair import fill_vessels

ROOT=Path(__file__).resolve().parent

class TeamModuleV6:
    def __init__(self,root=None):
        self.root=Path(root) if root else ROOT
        self.base=TeamModuleV5(self.root)
        self.config=json.loads((self.root/'he_v6/config.json').read_text(encoding='utf-8'))
        self.config_hash=hashlib.sha256((self.root/'he_v6/config.json').read_bytes()).hexdigest()
        path=self.root/'he_v6/hemorrhage_discriminator.joblib'
        with path.open('rb') as f:check=hashlib.file_digest(f,'sha256').hexdigest()
        if check!=self.config['model_sha256']:raise ValueError('HE weights and thresholds do not match')
        self.he=HemorrhageDiscriminator(path)

    def hemorrhage(self,source,fov,original_rgb=None,matrix=None):
        if (original_rgb is None)!=(matrix is None):raise ValueError('Supply both original RGB and original-to-canvas matrix')
        canonical=self.he.predict_score(source,fov)
        if original_rgb is not None:
            nf=fov_for_he(original_rgb);native,mask=resized(original_rgb,nf,self.config['native_max_side'])
            raw_score=self.he.predict_score(native,mask)
            projected=project_native_score(raw_score,matrix,fov.shape,(original_rgb.shape[1],original_rgb.shape[0]))
            score=np.maximum(canonical,projected);threshold=self.config['detect_threshold'];mode='canonical_plus_native1280'
        else:
            score=canonical;threshold=self.config['canonical_detect_threshold'];mode='canonical_only'
        score[~fov]=0;binary=clean_he(score,fov,threshold)
        protect=ndi.binary_dilation((score>=self.config['protect_threshold'])&fov,iterations=1)&fov
        return dict(hemorrhage_score=score,hemorrhage_canonical_score=canonical,hemorrhage_mask=binary,
                    hemorrhage_protection_mask=protect,hemorrhage_threshold=threshold,hemorrhage_mode=mode)

    def process(self,normalized_rgb,fov_mask,original_rgb=None,matrix=None):
        fov=np.asarray(fov_mask,bool);source=normalized_rgb
        he=self.hemorrhage(source,fov,original_rgb,matrix);base=self.base.process(source,fov)
        raw_vessel=base['vessel_mask'].copy();corrected=raw_vessel&~he['hemorrhage_protection_mask']
        repair=base['repair_mask']&~he['hemorrhage_protection_mask']
        fill=fill_vessels(source,repair,fov,dilation_radius=0)
        pca_mask=base['anomaly_mask'].copy();pca_score=base['score'].copy();combined=pca_mask|he['hemorrhage_mask']
        base.update(vessel_mask_v2=raw_vessel,vessel_mask=corrected,vessel_score_v2=base['vessel_score'].copy(),
                    repair_mask_v5=base['repair_mask'].copy(),filled_rgb_v5=base['filled_rgb'].copy(),
                    pca_anomaly_mask=pca_mask,pca_score=pca_score,pca_analysis_mask=base['valid_mask'].copy(),
                    he_analysis_mask=fov.copy(),combined_anomaly_mask=combined,anomaly_mask=combined,
                    score=np.maximum(pca_score/base['threshold'],he['hemorrhage_score']/he['hemorrhage_threshold']),
                    threshold=1.,**fill,**he)
        base['vessel_score'][he['hemorrhage_protection_mask']]=0
        base['interpretation']='Normal-only PCA candidates PLUS separately label-supervised HE candidates. Not disease diagnosis.'
        base['he_model_sha256']=self.config['model_sha256'];base['he_config_sha256']=self.config_hash
        return base
