"""MSSCL + repeated individualized retinal background learning, PR2020.

Correspondence: paper Sec.3 (green channel), Eq.2 normal dictionary,
Eq.3 L1 sparse codes, Eq.5 8 coding scales, Sec.4.1.2 interpolated
background space and Eq.6 RPCA, Sec.4.2 repeated learning with ORIGINAL
F_BL as the last column of both decompositions.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,json,time,warnings
import numpy as np
from scipy import ndimage as ndi
from sklearn.decomposition import MiniBatchDictionaryLearning
from threadpoolctl import threadpool_limits
from .numerics import sparse_family,robust_pca,tv_inpaint

@dataclass
class IRBConfig:
    atoms:int=300
    dictionary_beta:float=.001
    dictionary_epochs:int=150
    coding_scales:int=8
    interpolation_images:int=6
    interpolation_lambda:float=.25
    salient_threshold:float=20.
    repeat_rounds:int=1
    # The paper does not specify these ROI/area/numerical solver settings.
    roi_coverage:float=.95
    roi_erosion:int=3
    large_area:int=64
    rpca_alpha:float|None=None
    rpca_tolerance:float=1e-5
    rpca_max_iter:int=150
    coding_tolerance:float=1e-3
    coding_max_iter:int=6000
    tv_max_iter:int=5000
    tv_tolerance:float=1e-5
    seed:int=20261212
    threads:int=4

def green(image):
    a=np.asarray(image)
    if a.dtype!=np.uint8:raise ValueError('Expected uint8 image in the 0-255 intensity scale')
    if a.ndim==2:return a.astype(np.float64)
    if a.ndim==3 and a.shape[2]==3:return a[:,:,1].astype(np.float64)
    raise ValueError('Expected HxW gray or HxWx3 RGB')

def _hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

class IRBModel:
    def __init__(self,config=None):
        self.config=config or IRBConfig();self.thresholds={};self.fit_metadata={}

    def fit(self,images,masks,training_ids=None):
        images=list(images);masks=[np.asarray(m,bool) for m in masks]
        if len(images)<4 or len(images)!=len(masks):raise ValueError('At least 4 aligned normal images and corresponding masks are required')
        planes=[green(im) for im in images];self.shape=planes[0].shape
        if any(g.shape!=self.shape or m.shape!=self.shape for g,m in zip(planes,masks)):raise ValueError('Training images must share one aligned canvas')
        coverage=np.mean(np.stack(masks),axis=0);self.roi=coverage>=self.config.roi_coverage
        if self.config.roi_erosion:self.roi=ndi.binary_erosion(self.roi,iterations=self.config.roi_erosion)
        if self.roi.sum()<100:raise ValueError('Insufficient common normal ROI; check alignment')
        count=np.sum(masks,axis=0);self.normal_mean=np.sum(np.stack(planes)*np.stack(masks),axis=0)/np.maximum(count,1)
        x=np.stack([np.where(m[self.roi],g[self.roi],self.normal_mean[self.roi]) for g,m in zip(planes,masks)])
        norms=np.linalg.norm(x,axis=1);x/=np.maximum(norms[:,None],1e-12)
        start=time.monotonic()
        with threadpool_limits(limits=self.config.threads):
            # Exact row-span coordinates; no variance-truncating PCA substitutes
            # for the learned dictionary. All nonzero numerical directions stay.
            values,u=np.linalg.eigh(x@x.T);keep=values>max(values[-1]*1e-12,1e-14)
            values=values[keep];u=u[:,keep];s=np.sqrt(values)
            basis=(u.T@x)/s[:,None];coordinates=u*s[None,:]
            lossless_error=float(np.max(np.abs(coordinates@coordinates.T-x@x.T)))
            learner=MiniBatchDictionaryLearning(n_components=self.config.atoms,alpha=self.config.dictionary_beta,
                max_iter=self.config.dictionary_epochs,batch_size=min(16,len(x)),fit_algorithm='lars',
                transform_algorithm='lasso_lars',random_state=self.config.seed,tol=1e-5,max_no_improvement=20)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');learner.fit(coordinates)
            self.basis=basis.astype(np.float32);self.atom_coordinates=learner.components_.astype(np.float64)
            # Maintain Eq.2 atom-norm constraint after storing the pixel basis.
            h=self.basis.astype(np.float64)@self.basis.astype(np.float64).T
            atom_norm=np.sqrt(np.maximum(np.sum((self.atom_coordinates@h)*self.atom_coordinates,axis=1),0))
            self.atom_coordinates/=np.maximum(atom_norm,1.)[:,None]
        self.fit_metadata=dict(normal_training_count=len(images),training_ids=training_ids or [],
            training_image_pixel_sha256=[_hash(np.asarray(im)) for im in images],normal_vectors_unit_normalized=True,
            green_channel=True,atoms=self.config.atoms,normal_numeric_rank=int(len(s)),
            lossless_coordinate_gram_error=lossless_error,roi_pixels=int(self.roi.sum()),
            dictionary_iterations=int(learner.n_iter_),dictionary_steps=int(learner.n_steps_),
            training_seconds=time.monotonic()-start,training_warnings=[str(w.message) for w in caught],
            scope='Normal-only global-image dictionary; no lesion masks or lesion labels fitted')
        return self

    def _family(self,learning,valid):
        q=self.basis[:,valid[self.roi]].astype(np.float64);a=self.atom_coordinates
        h=q@q.T;w,v=np.linalg.eigh(h);keep=w>max(w[-1]*1e-12,1e-14);w=w[keep];v=v[:,keep]
        design=(np.sqrt(w)[:,None]*v.T)@a.T
        # Eq.3 uses gray F_BL at the physical 0-255 scale. Only normal
        # training columns are explicitly unit-normalized by the paper.
        target=learning[valid];compressed=(v.T@(q@target))/np.sqrt(w)
        lambdas=np.array([1/(2.**(i-2)) for i in range(1,self.config.coding_scales+1)])
        coef,info=sparse_family(design,compressed,lambdas,self.config.coding_tolerance,self.config.coding_max_iter)
        backgrounds=q.T@(a.T@coef)
        info['lambdas']=lambdas.tolist();info['no_l2_penalty']=True
        return backgrounds,info

    def _pass(self,learning,original,valid):
        b,coding=self._family(learning,valid)
        scales=np.array(coding['lambdas']);anchor=int(np.argmin(np.abs(scales-self.config.interpolation_lambda)))
        if abs(scales[anchor]-self.config.interpolation_lambda)>1e-12:raise ValueError('Interpolation lambda must be in coding scales')
        current=learning[valid]
        extras=[(j/(self.config.interpolation_images+1))*b[:,anchor]+(1-j/(self.config.interpolation_images+1))*current for j in range(1,self.config.interpolation_images+1)]
        target=original[valid]
        matrix=np.column_stack([b,*extras,target])/255.
        low,sparse,rpca=robust_pca(matrix,self.config.rpca_alpha,self.config.rpca_tolerance,self.config.rpca_max_iter)
        background=original.copy();signed=np.zeros(self.shape);background[valid]=low[:,-1]*255;signed[valid]=sparse[:,-1]*255
        single=original.copy();single[valid]=b[:,anchor]
        return dict(background=background,score=np.abs(signed),signed_residual=signed,single_sc_score=np.where(valid,np.abs(original-single),0),
                    coding=coding,rpca=rpca,target_sha256=_hash(target),background_space_columns=matrix.shape[1])

    def _suppress(self,original,score,valid):
        salient=ndi.binary_fill_holes((score>self.config.salient_threshold)&valid)&valid
        labels,n=ndi.label(salient,np.ones((3,3)));sizes=np.bincount(labels.ravel());large=np.zeros_like(salient)
        if n:
            keep=sizes>=self.config.large_area;keep[0]=False;large=keep[labels]
        small=salient&~large;modified=original.copy()
        # Sec.4.2 says a mean intensity VALUE over corresponding normal
        # regions: use one scalar per connected large region, not a new
        # learned disease template or a lesion-supervised estimate.
        for label in np.unique(labels[large]):
            region=labels==label;modified[region]=float(np.mean(self.normal_mean[region]))
        modified,tv=tv_inpaint(modified,small,self.config.tv_max_iter,self.config.tv_tolerance)
        return modified,salient,dict(salient_pixels=int(salient.sum()),large_pixels=int(large.sum()),small_pixels=int(small.sum()),tv=tv)

    def reconstruct(self,image,fov_mask):
        source=green(image);fov=np.asarray(fov_mask,bool)
        if source.shape!=self.shape or fov.shape!=self.shape:raise ValueError('Canvas mismatch; align external images before training/prediction')
        valid=self.roi&fov
        if valid.sum()<100:raise ValueError('Too little target overlap with normal training ROI')
        start=time.monotonic();original=source.copy();learning=source.copy();stages=[];suppressions=[];first=None
        with threadpool_limits(limits=self.config.threads):
            for repeat in range(self.config.repeat_rounds+1):
                result=self._pass(learning,original,valid)
                if first is None:first=result
                stages.append(dict(coding=result['coding'],rpca=result['rpca'],target_sha256=result['target_sha256'],background_space_columns=result['background_space_columns']))
                if repeat<self.config.repeat_rounds:
                    learning,salient,info=self._suppress(original,result['score'],valid);suppressions.append(info)
        warnings_list=[]
        if not all(x['rpca']['converged'] for x in stages):warnings_list.append('rpca_iteration_limit')
        if not all(s['converged'] for x in stages for s in x['coding']['solutions']):warnings_list.append('lasso_kkt_tolerance_not_met')
        if not all(x['tv']['converged'] for x in suppressions):warnings_list.append('small_region_tv_iteration_limit')
        return dict(background=result['background'].astype(np.float32),score=result['score'].astype(np.float32),
            stage1_score=first['score'].astype(np.float32),single_sc_score=first['single_sc_score'].astype(np.float32),
            analysis_mask=valid,modified_learning_image=np.clip(learning,0,255).astype(np.uint8),
            metadata=dict(stages=stages,suppressions=suppressions,original_target_unchanged=all(x['target_sha256']==stages[0]['target_sha256'] for x in stages),
                analysis_fov_coverage=float(valid.sum()/max(1,fov.sum())),seconds=time.monotonic()-start,warnings=warnings_list,
                score_scope='Green-channel residual magnitude, not disease probability'))

    def calibrate(self,images,masks,quantile=.995,calibration_ids=None):
        images=list(images);masks=list(masks)
        if len(images)!=len(masks) or not 0<quantile<1:raise ValueError('Matching calibration images/masks and quantile in (0,1) required')
        training_hashes=set(self.fit_metadata.get('training_image_pixel_sha256',[]))
        if any(_hash(np.asarray(im)) in training_hashes for im in images):raise ValueError('Calibration must use held-out normal images, not exact training duplicates')
        values={k:[] for k in ['score','stage1_score','single_sc_score']};records=[]
        for image,mask in zip(images,masks):
            result=self.reconstruct(image,mask);valid=result['analysis_mask']
            for k in values:values[k].append(result[k][valid])
            records.append(result['metadata'])
        if not records:raise ValueError('Normal calibration images required')
        self.thresholds={k:max(1e-6,float(np.quantile(np.concatenate(v),quantile))) for k,v in values.items()}
        self.calibration_metadata=dict(normal_calibration_count=len(records),quantile=quantile,calibration_ids=calibration_ids or [],
            thresholds=self.thresholds,normal_only=True,records=records)
        return self.thresholds

    def predict(self,image,fov_mask):
        result=self.reconstruct(image,fov_mask)
        if not self.thresholds:raise ValueError('Calibrate with held-out normal images before requesting binary predictions')
        result['anomaly_mask']=(result['score']>self.thresholds['score'])&result['analysis_mask']
        result['threshold']=self.thresholds['score'];return result

    def save(self,path):
        meta=dict(format='irb2020_global_dictionary_v1',config=asdict(self.config),shape=self.shape,
            fit=self.fit_metadata,thresholds=self.thresholds,calibration=getattr(self,'calibration_metadata',{}))
        np.savez_compressed(path,basis=self.basis,atom_coordinates=self.atom_coordinates,roi=self.roi,normal_mean=self.normal_mean.astype(np.float32),metadata=np.array(json.dumps(meta,ensure_ascii=False,allow_nan=False)))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            meta=json.loads(str(a['metadata']));m=cls(IRBConfig(**meta['config']))
            m.basis=a['basis'];m.atom_coordinates=a['atom_coordinates'];m.roi=a['roi'];m.normal_mean=a['normal_mean'].astype(float)
            m.shape=tuple(meta['shape']);m.fit_metadata=meta['fit'];m.thresholds=meta['thresholds'];m.calibration_metadata=meta['calibration']
        return m
