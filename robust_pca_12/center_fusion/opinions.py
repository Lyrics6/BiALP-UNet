"""Check independent checkpoints over identical variations, returning original-image coordinates."""
from evidence import *
from views import VIEWS
from retina_centers.heatmap_geometry import letterbox
from retina_centers.heatmap_model import probability_maps
from retina_centers.heatmap_fusion import heatmap_point
from retina_centers.heatmap_anatomy import regularize_heatmap
from retina_centers.balanced_anatomy import apply_prior
import torch

@torch.inference_mode()
def augmented(rgb,models,radius):
    im,geo=letterbox(rgb,512)
    batch=[]
    for angle,scale,gamma in VIEWS:
        M=cv2.getRotationMatrix2D((255.5,255.5),angle,scale)
        pic=cv2.warpAffine(im,M,(512,512))
        if gamma!=1:pic=cv2.LUT(pic,np.round(255*(np.arange(256)/255)**gamma).astype(np.uint8))
        batch.append(pic)
    device=models[0].device
    inputs=torch.from_numpy(np.stack(batch).transpose(0,3,1,2).copy()).to(device).float()/255
    net=[*models[0].models,models[1].model]
    with torch.autocast(device.type,enabled=device.type=='cuda'):
        maps=[probability_maps(m,inputs,flip=True).cpu().numpy() for m in net]
    result=[]
    for i,arr in enumerate(maps):
        pts=[]
        for j,(angle,scale,gamma) in enumerate(VIEWS):
            def undo(a):
                h,w=a.shape
                M=cv2.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),-angle,1/scale)
                b=cv2.warpAffine(a,M,(w,h))
                return b/max(b.sum(),1e-8)
            od=heatmap_point(undo(arr[j,1]),geo)
            if i<len(net)-1:
                map=apply_prior(undo(arr[j,0]),geo,od,radius,models[0].config['postprocess'])
            else:
                cfg=models[1].config
                map=regularize_heatmap(undo(arr[j,0]),geo,od,radius,cfg['prior'],cfg['prior_strength'])
            pts.append(heatmap_point(map,geo).tolist())
        result.append(pts)
    return result
if __name__=='__main__':
    torch.set_num_threads(2)
    models=expert_models()
    count=0
    for r in info():
        path=OUT/'aug'/(r['sha']+'.json')
        if path.exists():continue
        a=get(OUT/'vessels'/path.name)
        if a['stage']['risk'][1]<.5:continue
        save(path,augmented(read_pixels(r),models,a['radius']))
        count+=1
    print(count)
