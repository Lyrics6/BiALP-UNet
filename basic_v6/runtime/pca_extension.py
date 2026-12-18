"""Normal-only PCA reconstruction, calibrated anomaly localization and honest evaluation."""
from pathlib import Path
import argparse,csv,hashlib,html,json,sys
import cv2,numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageDraw,ImageFont
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score,average_precision_score

SEED=20261206

def read_rgb(path):
    return np.asarray(Image.open(path).convert('RGB')).copy()

def read_mask(path):return np.asarray(Image.open(path).convert('L'))>127

def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def panel(images,titles,width=360):
    thumbs=[Image.fromarray(a).convert('RGB') for a in images]
    thumbs=[im.resize((width,round(im.height*width/im.width))) for im in thumbs]
    out=Image.new('RGB',(width*len(thumbs),max(im.height for im in thumbs)+42),'white');draw=ImageDraw.Draw(out)
    try:font=ImageFont.truetype('DejaVuSans.ttf',15)
    except OSError:font=ImageFont.load_default(size=15)
    for i,(im,title) in enumerate(zip(thumbs,titles)):
        out.paste(im,(i*width,42));draw.text((i*width+8,10),title,fill='black',font=font)
    return out

class NormalPCA:
    def fit(self,images,masks,max_components=20):
        if len(images)<4:raise ValueError('At least four normal training images required')
        shape=images[0].shape
        if any(im.shape!=shape for im in images):raise ValueError('All images must share one canvas')
        self.roi=np.mean(np.stack(masks),axis=0)>=.95
        self.roi=ndi.binary_erosion(self.roi,iterations=3)
        if self.roi.sum()<100:raise ValueError('Normal training FOV overlap is insufficient')
        x=np.stack([im[self.roi].astype(np.float32).ravel() for im in images])
        valid=np.stack([np.repeat(m[self.roi],3) for m in masks])
        mean=np.sum(x*valid,axis=0)/np.maximum(valid.sum(axis=0),1)
        x=np.where(valid,x,mean)
        maximum=min(max_components,len(images)-1,x.shape[1])
        pca=PCA(n_components=maximum,svd_solver='randomized',random_state=SEED,iterated_power=3).fit(x)
        cumulative=np.cumsum(pca.explained_variance_ratio_)
        k=min(maximum,int(np.searchsorted(cumulative,.95)+1))
        self.mean=pca.mean_.astype(np.float32);self.components=pca.components_[:k].astype(np.float32)
        self.variance=pca.explained_variance_ratio_[:k].tolist();self.shape=shape;self.threshold=None
        self.training_count=len(images)
        return self

    def reconstruct(self,rgb,fov):
        if tuple(rgb.shape)!=tuple(self.shape) or fov.shape!=rgb.shape[:2]:raise ValueError('PCA canvas/FOV mismatch')
        valid=np.repeat(fov[self.roi],3)
        x=np.where(valid,rgb[self.roi].astype(np.float32).ravel(),self.mean)
        estimate=self.mean+self.components.T@(self.components@(x-self.mean))
        output=rgb.astype(np.float32).copy();output[self.roi]=estimate.reshape(-1,3)
        score=np.sqrt(np.mean((rgb.astype(np.float32)-output)**2,axis=2))
        score[~(fov&self.roi)]=0
        return np.clip(output,0,255),score

    def calibrate(self,images,masks):
        # Only held-out normal calibration images enter this threshold.
        scores=[]
        for im,m in zip(images,masks):
            _,s=self.reconstruct(im,m);scores.append(s[m&self.roi])
        # A 2-level floor prevents roundoff/quantization residuals in nearly
        # exact low-rank normal sets from turning the whole ROI into a candidate.
        self.threshold=max(2.0,float(np.quantile(np.concatenate(scores),.995)))
        return self.threshold

    def predict(self,rgb,fov):
        if self.threshold is None:raise ValueError('Calibrate with held-out normals before inference')
        reconstruction,score=self.reconstruct(rgb,fov);valid=fov&self.roi
        binary=(score>self.threshold)&valid
        labels,count=ndi.label(binary,np.ones((3,3)))
        luminance=rgb.astype(np.float32)@np.array([.299,.587,.114],np.float32)
        final=np.zeros_like(binary)
        objects=ndi.find_objects(labels)
        for n,slices in enumerate(objects,1):
            if slices is None:continue
            y,x=slices;y0=max(0,y.start-4);y1=min(rgb.shape[0],y.stop+4);x0=max(0,x.start-4);x1=min(rgb.shape[1],x.stop+4)
            component=labels[y0:y1,x0:x1]==n
            if component.sum()<3:continue
            ring=ndi.binary_dilation(component,iterations=3)&~component&valid[y0:y1,x0:x1]
            if ring.sum()<3:continue
            local=luminance[y0:y1,x0:x1];background=float(local[ring].mean())
            # Explicitly simplified local contrast rule; not an exact reproduction of paper 3.3.
            contrast=abs(float(local[component].mean())-background)
            if contrast>=max(2.,.02*background):final[y0:y1,x0:x1]|=component
        values=score[valid]
        if len(values)<100:raise ValueError('Target FOV has too little overlap with the fixed training ROI')
        tail=max(1,int(np.ceil(.01*len(values))))
        image_score=float(np.partition(values,len(values)-tail)[-tail:].mean())
        return dict(reconstruction=reconstruction.astype(np.uint8),score=score,anomaly_mask=final,candidate_mask=binary,valid_mask=valid,image_score=image_score,coverage=float(valid.sum()/max(1,fov.sum())))

    def save(self,path):
        np.savez_compressed(path,mean=self.mean,components=self.components,roi=self.roi,shape=np.array(self.shape),variance=np.array(self.variance),threshold=np.array(self.threshold),training_count=np.array(self.training_count))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as a:
            m=cls();m.mean=a['mean'];m.components=a['components'];m.roi=a['roi'];m.shape=tuple(a['shape']);m.variance=a['variance'].tolist();m.threshold=float(a['threshold']);m.training_count=int(a['training_count'])
        return m

def evaluate_normal_split(data_root,output,stage='filled_rgb'):
    manifest=json.loads((data_root/'manifest.json').read_text())
    normal=[r for r in manifest if r['normal_candidate'] and not r['quality_flags']]
    if len(normal)<16:raise ValueError(f'Only {len(normal)} quality-eligible normal candidates; review localization before PCA')
    names=sorted(r['image_id'] for r in normal)
    if '24_training' not in names:raise ValueError('Frozen reference must stay in the normal training pool')
    names.remove('24_training');rng=np.random.default_rng(SEED);names=list(rng.permutation(names))
    test=sorted(names[:4]);calib=sorted(names[4:8]);train=sorted(names[8:]+['24_training'])
    load=lambda k:read_rgb(data_root/k/f'{stage}.png')
    mask=lambda k:read_mask(data_root/k/'fov_mask.png')
    model=NormalPCA().fit([load(k) for k in train],[mask(k) for k in train]);model.calibrate([load(k) for k in calib],[mask(k) for k in calib])
    output.mkdir(parents=True,exist_ok=True);model.save(output/'normal_pca.npz')
    split=dict(seed=SEED,train=train,calibration=calib,normal_test=test,excluded_quality=[r['image_id'] for r in manifest if r['normal_candidate'] and r['quality_flags']],known_abnormal_test=sorted(r['image_id'] for r in manifest if r['known_abnormal']),normal_status='Official seven-image abnormality list excluded; remaining images are normal candidates, not newly clinically certified.')
    dump(output/'split_manifest.json',split)
    rows=[]
    for key,label in [(k,0) for k in test]+[(k,1) for k in split['known_abnormal_test']]:
        im=load(key);fov=mask(key);result=model.predict(im,fov)
        save_case(output/key,im,result,model.threshold)
        rows.append(dict(image_id=key,known_abnormal=label,image_score=result['image_score'],candidate_fraction=float(result['candidate_mask'][result['valid_mask']].mean()),anomaly_fraction=float(result['anomaly_mask'][result['valid_mask']].mean()),roi_coverage=result['coverage']))
    with (output/'image_scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    y=[r['known_abnormal'] for r in rows];s=[r['image_score'] for r in rows]
    summary=dict(stage=stage,training_count=len(train),calibration_count=len(calib),normal_test_count=len(test),abnormal_image_count=sum(y),components=len(model.components),retained_training_variance=sum(model.variance),pixel_threshold=model.threshold,roi_pixels=int(model.roi.sum()),image_level_roc_auc=float(roc_auc_score(y,s)),image_level_average_precision=float(average_precision_score(y,s)),normal_test_candidate_fraction_mean=float(np.mean([r['candidate_fraction'] for r in rows if not r['known_abnormal']])),normal_test_anomaly_fraction_mean=float(np.mean([r['anomaly_fraction'] for r in rows if not r['known_abnormal']])),pixel_lesion_ground_truth_available=False,evaluation_scope='Exploratory image-level evaluation: seven DRIVE known-abnormal images versus four held-out normal candidates. Upstream vessel model has seen some of these images for vessel training. Not a blind end-to-end test.',threshold_selection='max(2 intensity levels, 99.5 percentile of pixel residuals on four held-out normal calibration images); no abnormal test scores used for tuning.',postprocess='Minimum area 3 pixels and simplified neighborhood luminance contrast >= max(2, 0.02*background).')
    dump(output/'summary.json',summary)
    return model,summary

def save_case(folder,rgb,result,threshold):
    folder.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgb).save(folder/'input_rgb.png')
    Image.fromarray(result['reconstruction']).save(folder/'reconstruction.png')
    Image.fromarray(result['anomaly_mask'].astype(np.uint8)*255).save(folder/'anomaly_mask.png')
    Image.fromarray(result['candidate_mask'].astype(np.uint8)*255).save(folder/'candidate_mask.png')
    Image.fromarray(result['valid_mask'].astype(np.uint8)*255).save(folder/'analysis_mask.png')
    Image.fromarray(np.clip(result['score']*256,0,65535).astype(np.uint16)).save(folder/'residual_u16.png')
    overlay=rgb.copy();m=result['anomaly_mask'];overlay[m]=(.45*overlay[m]+.55*np.array([255,0,160])).astype(np.uint8)
    # Fixed score/threshold display scale, shared between every image.
    heat=cv2.applyColorMap(np.uint8(np.clip(result['score']/max(threshold*2,1),0,1)*255),cv2.COLORMAP_TURBO)[:,:,::-1].copy();heat[~result['valid_mask']]=0
    fov=result['valid_mask'];yy,xx=np.where(fov);box=(slice(max(0,yy.min()-5),min(fov.shape[0],yy.max()+6)),slice(max(0,xx.min()-5),min(fov.shape[1],xx.max()+6)))
    panel([rgb[box],result['reconstruction'][box],heat[box],overlay[box]],['Input stage','PCA reconstruction','Residual (fixed scale)','Candidate overlay'],360).save(folder/'comparison.jpg',quality=92)
    dump(folder/'metadata.json',dict(image_score=result['image_score'],analysis_fov_coverage=result['coverage'],candidate_pixels=int(result['candidate_mask'].sum()),anomaly_pixels=int(result['anomaly_mask'].sum()),pixel_threshold=threshold,score_interpretation='Reconstruction residual, not calibrated disease probability'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--five-results',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve();model,summary=evaluate_normal_split(a.prepared.resolve(),out/'with_vessel_removal','filled_rgb')
    # Identical normal split and protocol; the input stage is the only changed factor.
    _,baseline=evaluate_normal_split(a.prepared.resolve(),out/'without_vessel_removal','normalized')
    if a.five_results:
        for d in sorted(a.five_results.iterdir()):
            if not d.is_dir():continue
            im=read_rgb(d/'normalized/filled_rgb.png');fov=read_mask(d/'normalized/fov_mask.png')
            result=model.predict(im,fov);save_case(out/'idrid_visual_only'/d.name,im,result,model.threshold)
    dump(out/'experiment_summary.json',dict(with_vessel_removal=summary,without_vessel_removal=baseline,idrid_scope='Five selected IDRiD cases are out-of-domain visual inspection only. No pixel Dice or clinical classification is claimed.'))
    print(json.dumps(dict(with_vessel_removal=summary,without_vessel_removal=baseline),ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
