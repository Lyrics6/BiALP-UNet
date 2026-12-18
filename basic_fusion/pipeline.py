"""Full-fusion upstream. All four previous modes remain available for comparison."""
from pathlib import Path
import sys,os
HOME=Path(__file__).resolve().parent
BASE=HOME.parent
STAGES=BASE/'robust_pca_12'
CF=STAGES/'center_fusion'
sys.path.insert(0,str(CF))
from fusion import combine,load_model
from evidence import arcades,base,expert_models,REF,RC
from common import sha,get,lock,save,np,BASIC,TARGET
import preprocess
from PIL import Image
from quality import cv2
import importlib.util

VERSION='full_fusion_20261213'
MODES=('full','automatic','selective','stage1','original')
def decide(d,aug,params):
    od,prev=d['points']
    result=dict(previous=prev,od=od,auto=prev,proposed=prev,status='retain',reason='stable')
    if d['stage']['risk'][1]>=.5:result=combine(d,aug,params)
    result.update(original=d['network'],risk=d['stage']['risk'],stage=d['stage'],diameter=2*d['radius'])
    return result

def choose(result,mode='full'):
    if mode not in MODES:raise ValueError(mode)
    if mode=='original':return np.array(result['original'],float)
    if mode=='selective':
        p=np.array(result['original'],float)
        if result['status']=='automatic':p[1]=result['auto']
        return p
    key={'full':'proposed','automatic':'auto','stage1':'previous'}[mode]
    return np.array([result['od'],result[key]],float)
def from_views(rgb,points,v,models,params,device):
    d=base(np.asarray(points).tolist(),v,rgb.shape[1],rgb.shape[0])
    aug=None
    if d['stage']['risk'][1]>=.5:
        from opinions import augmented
        d=arcades(rgb,d)
        if not models:models.extend(expert_models(device))
        aug=augmented(rgb,models,d['radius'])
    return decide(d,aug,params)

def frozen():
    spec=importlib.util.spec_from_file_location('preserved_basic_engine',BASIC/'upstream_adapter.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.verify_assets()
    return mod
class Renderer:
    def __init__(self,threads=3):
        mod=frozen()
        mod.torch.set_num_threads(1)
        cv2.setNumThreads(1)
        self.engine=mod.V6Basic()
        self.engine.he.estimator.n_jobs=threads
        self.engine.vessels.model.n_jobs=threads
        self.size=tuple(get(BASIC/'reference/config.json')['canvas_wh'])
        self.reference=Image.open(BASIC/'reference/reference.png').convert('RGB')
        self.refmask=Image.open(BASIC/'reference/reference_mask.png')
    def process(self,image,decision,mode='full'):
        pts=choose(decision,mode)
        m=preprocess.transform(pts,TARGET)
        aligned=preprocess.warp(image,m,self.size)
        field=preprocess.warp(preprocess.fov(image),m,self.size,True)
        norm,color=preprocess.normalize(aligned,self.reference,field,self.refmask)
        rgb=np.asarray(norm).copy()
        fov=np.asarray(field)>127
        v=self.engine.process(rgb,fov,np.asarray(image).copy(),m)
        warnings=[]
        if decision['stage']['low_contrast']:warnings.append('low_contrast')
        if decision['stage']['review']:warnings.append('landmark_unstable')
        if decision['status']=='review_only':warnings.append('conflicting_cues')
        out={k:v[k] for k in ['vessel_mask','repair_mask','vessel_score','hemorrhage_score','hemorrhage_mask','hemorrhage_protection_mask']}
        out.update(normalized=rgb,filled=v['filled_rgb'],fov=fov,centers=pts,matrix=m,color=color,
            original_size=list(image.size),vessel_fraction=float(v['vessel_mask'][fov].mean()),hemorrhage_mode=v['hemorrhage_mode'],
            outside_repair_max_abs_change=int(v['outside_repair_max_abs_change']),basic_version=VERSION+'_'+mode,
            center_review_reasons=warnings,center_decision=decision,center_mode=mode,
            basic_manifest_sha256=sha(HOME/'manifest.json') if (HOME/'manifest.json').exists() else None)
        return out
class Upstream:
    def __init__(self,device=None,mode='full'):
        from views import SubmissionCenterDetector
        self.net=SubmissionCenterDetector(device=device)
        self.models=[]
        self.params=load_model()
        self.renderer=Renderer()
        self.mode=mode
        self.version=VERSION+'_'+mode
    def run(self,path):
        from views import infer
        with Image.open(path) as f:image=f.convert('RGB')
        rgb=np.asarray(image)
        p=self.net.detect(rgb[:,:,::-1].copy())
        v=infer(self.net,rgb)
        decision=from_views(rgb,[p.od_center,p.fovea_center],v,self.models,self.params,self.net.device)
        out=self.renderer.process(image,decision,self.mode)
        out['views']=v
        return out

def write_stage(folder,output,source_sha,identity):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/'stages.npz'
    np.savez_compressed(path,**{k:v for k,v in output.items() if isinstance(v,np.ndarray)})
    meta={k:v for k,v in output.items() if not isinstance(v,np.ndarray)}
    meta.update(source_sha256=source_sha,stages_sha256=sha(path),identity=identity)
    save(folder/'metadata.json',meta)
