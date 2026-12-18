"""Fresh RGB normal-background PCA with explicit missing-FOV support.

The optional wide model learns from partially observed normal images and solves
coefficients only on observed target pixels. The common-support ablation uses
ordinary PCA projection. None of these routines reads test labels or image IDs.
"""
from pathlib import Path
import json
import cv2,numpy as np
from scipy import ndimage as ndi


def jnd(luminance):
    """Chen et al.2018 Eq6 (verified from the supplied PDF),beta=.02,l=30,h=180."""
    v=np.asarray(luminance,float);bounded=np.clip(v,0,255.)
    return np.where(bounded<=30,.6,np.where(bounded<=180,.02*bounded,3.6*10**(10/(256-bounded)-10/(256-180))))


def visual_boundaries(image,candidates,valid,minimum_area=3):
    labels,n=ndi.label(candidates,np.ones((3,3),bool));result=np.zeros_like(candidates);luminance=image.astype(np.float32)@np.array([.299,.587,.114],np.float32)
    for k,slices in enumerate(ndi.find_objects(labels),1):
        if slices is None:continue
        y,x=slices;yy=slice(max(0,y.start-3),min(image.shape[0],y.stop+3));xx=slice(max(0,x.start-3),min(image.shape[1],x.stop+3))
        component=labels[yy,xx]==k
        if component.sum()<minimum_area:continue
        neighbourhood=ndi.binary_dilation(component,np.ones((3,3),bool),iterations=2)&~component&valid[yy,xx]
        if neighbourhood.sum()<3:continue
        local=luminance[yy,xx];background=float(local[neighbourhood].mean())
        if abs(float(local[component].mean())-background)>=float(jnd(background)):result[yy,xx]|=component
    return result


def eigenspace(data,max_rank=32,retained=.95):
    mean=data.mean(0,dtype=np.float32);centered=data-mean
    gram=centered@centered.T/(len(data)-1)
    values,vectors=np.linalg.eigh(gram.astype(np.float64));order=np.argsort(values)[::-1];values=np.maximum(values[order],0);vectors=vectors[:,order]
    total=float(values.sum());eligible=int(np.sum(values>max(values.max()*1e-8,1e-10)))
    rank=min(max_rank,eligible,max(1,int(np.searchsorted(np.cumsum(values)/max(total,1e-12),retained)+1)))
    basis=(vectors[:,:rank].T.astype(np.float32)@centered)/np.sqrt((len(data)-1)*values[:rank,None]).astype(np.float32) if rank else np.empty((0,data.shape[1]),np.float32)
    return mean,basis,values[:rank].tolist(),float(values[:rank].sum()/max(total,1e-12))


class NormalBackgroundPCA:
    def __init__(self,wide=True,settings=None):self.wide=wide;self.settings=settings or {}
    def fit(self,images,fovs):
        if len(images)<8:raise ValueError('At least8 normal-fit images required')
        self.shape=images[0].shape
        if any(i.shape!=self.shape for i in images) or any(m.shape!=self.shape[:2] for m in fovs):raise ValueError('PCA training geometry mismatch')
        self.training_count=len(images);coverage=np.mean(np.stack(fovs),axis=0)
        fraction=self.settings.get('support_min_normal_fraction',.25) if self.wide else self.settings.get('common_baseline_support',.95)
        self.support=ndi.binary_erosion(coverage>=fraction,iterations=self.settings.get('border_erosion',3))
        if self.support.sum()<100:raise ValueError('Insufficient observed normal support')
        self.training_coverage=coverage.astype(np.float32)
        data=np.stack([im[self.support].astype(np.float32).ravel() for im in images]);observed=np.stack([np.repeat(f[self.support],3) for f in fovs])
        valid_count=observed.sum(0);self.observed_count=valid_count.reshape(-1,3)[:,0].astype(np.int16)
        normal_mean=np.sum(data*observed,axis=0)/np.maximum(valid_count,1);work=np.where(observed,data,normal_mean).astype(np.float32)
        iterations=self.settings.get('em_iterations',3) if self.wide else 0
        for step in range(iterations+1):
            self.mean,self.components,self.eigenvalues,self.retained_variance=eigenspace(work,self.settings.get('pca_max_rank',32),self.settings.get('pca_retained_variance',.95))
            if step<iterations:
                reconstruction=(work-self.mean)@self.components.T@self.components+self.mean
                work[~observed]=reconstruction[~observed]
        self.threshold=None;return self
    def reconstruct(self,image,fov):
        if image.shape!=self.shape or fov.shape!=self.shape[:2]:raise ValueError('Image/mask does not match frozen PCA canvas')
        valid_pixels=fov&self.support;valid=np.repeat(fov[self.support],3)
        if valid_pixels.sum()<100:raise ValueError('Too little FOV overlaps learned support')
        vector=image[self.support].astype(np.float32).ravel()-self.mean
        if self.wide:
            basis=self.components[:,valid];gram=basis@basis.T
            ridge=self.settings.get('ridge',1e-3)*max(float(np.trace(gram)/max(1,len(gram))),1e-4)
            coefficients=np.linalg.solve(gram+ridge*np.eye(len(gram),dtype=np.float32),basis@vector[valid]) if len(gram) else np.empty(0,np.float32)
        else:coefficients=self.components@np.where(valid,vector,0.)
        reconstructed=self.mean+self.components.T@coefficients
        output=image.astype(np.float32).copy();output[self.support]=reconstructed.reshape(-1,3)
        score=np.sqrt(np.mean((image.astype(np.float32)-output)**2,axis=2));score[~valid_pixels]=0
        return np.clip(output,0,255).astype(np.uint8),score.astype(np.float32),valid_pixels
    def calibrate(self,images,fovs):
        pixels=[];image_scores=[]
        for image,fov in zip(images,fovs):
            _,score,valid=self.reconstruct(image,fov);values=score[valid];pixels.append(values)
            top=max(1,int(np.ceil(.01*len(values))));image_scores.append(float(np.partition(values,len(values)-top)[-top:].mean()))
        self.threshold=max(self.settings.get('residual_floor',2.),float(np.quantile(np.concatenate(pixels),self.settings.get('normal_pixel_quantile',.995))))
        self.calibration_count=len(images);self.image_review_threshold=float(np.quantile(image_scores,.95));return self.threshold
    def predict(self,image,fov):
        if self.threshold is None:raise ValueError('Calibrate on held-out normal candidates before prediction')
        reconstruction,score,valid=self.reconstruct(image,fov);candidates=(score>self.threshold)&valid
        final=visual_boundaries(image,candidates,valid,self.settings.get('component_min_area',3))
        values=score[valid];top=max(1,int(np.ceil(.01*len(values))));image_score=float(np.partition(values,len(values)-top)[-top:].mean())
        return dict(reconstruction=reconstruction,score=score,analysis=valid,candidates=candidates,anomaly=final,
                    image_score=image_score,coverage=float(valid.sum()/max(1,fov.sum())),image_review=image_score>self.image_review_threshold)
    def save(self,path):
        path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
        meta=dict(shape=list(self.shape),wide=self.wide,settings=self.settings,training_count=self.training_count,calibration_count=self.calibration_count,
                  threshold=self.threshold,image_review_threshold=self.image_review_threshold,retained_variance=self.retained_variance,eigenvalues=self.eigenvalues)
        np.savez_compressed(path,mean=self.mean,components=self.components,support=self.support,training_coverage=self.training_coverage,
                            observed_count=self.observed_count,metadata=np.array(json.dumps(meta)))
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z['metadata']));m=cls(meta['wide'],meta['settings'])
            for key,value in meta.items():setattr(m,key,tuple(value) if key=='shape' else value)
            for key in ['mean','components','support','training_coverage','observed_count']:setattr(m,key,z[key])
        return m
