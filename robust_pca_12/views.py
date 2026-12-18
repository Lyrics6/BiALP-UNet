"""Test-time stability on five views. No masks or annotated coordinates are inputs."""
from common import *
from PIL import Image
import cv2,torch
from retina_centers.submission_centers import SubmissionCenterDetector,estimate_field,letterbox,probability_maps,decode_submission
from retina_centers.heatmap_geometry import network_to_original
from retina_centers.heatmap_fusion import heatmap_point
VIEWS=[(0,1,1),(-10,1,1),(10,1,1),(0,.94,.84),(0,1.045,1.14)]
def concentration(heat,geo,p,diam):
    h,w=heat.shape
    y,x=np.indices((h,w))
    pix=network_to_original(np.stack([(x+.5)*512/w-.5,(y+.5)*512/h-.5],-1),geo)
    d=np.linalg.norm(pix-p,axis=-1)/diam
    return float((heat*np.minimum(d,.15)).sum()/max(heat.sum(),1e-8))
@torch.inference_mode()
def infer(engine,rgb):
    rad,low=estimate_field(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    im,geo=letterbox(rgb,512)
    batch=[]
    for angle,scale,gamma in VIEWS:
        M=cv2.getRotationMatrix2D((255.5,255.5),angle,scale)
        pic=cv2.warpAffine(im,M,(512,512))
        if gamma!=1:pic=cv2.LUT(pic,np.round(255*(np.arange(256)/255)**gamma).astype(np.uint8))
        batch.append(pic)
    inputs=torch.from_numpy((np.stack(batch).astype(np.float32)/255).transpose(0,3,1,2).copy()).to(engine.device)
    with torch.autocast(engine.device.type,enabled=engine.device.type=='cuda'):
        maps={key:probability_maps(engine.models[key],inputs,flip=True).cpu().numpy() for key in ('fovea','od_a','od_b')}
    pts,spread,odgap=[],[],[]
    for j,(angle,scale,_) in enumerate(VIEWS):
        def undo(a):
            h,w=a.shape
            if j==0:return a
            M=cv2.getRotationMatrix2D(((w-1)*.5,(h-1)*.5),-angle,1/scale)
            b=cv2.warpAffine(a,M,(w,h))
            return b/max(b.sum(),1e-9)
        f=np.stack([undo(a) for a in maps['fovea'][j]])
        a,b=[undo(maps[k][j,1]) for k in ('od_a','od_b')]
        od=(a+b)*.5
        op,fp,_,fh=decode_submission(f,od,geo,rad,engine.config)
        pts.append(np.stack([op,fp]))
        spread.append([concentration(od,geo,op,2*rad),concentration(fh,geo,fp,2*rad)])
        odgap.append(np.linalg.norm(heatmap_point(a,geo)-heatmap_point(b,geo))/(2*rad))
    return dict(diameter=2*rad,low_contrast=low,points=np.array(pts).tolist(),width=spread,od_gap=float(np.median(odgap)))
def advise(v,centers):
    pts=np.array(v['points'])
    d=v['diameter']
    midpoint=np.median(pts,axis=0)
    scatter=np.quantile(np.linalg.norm(pts-midpoint,axis=-1),.8,axis=0)/d
    width=np.median(v['width'],axis=0)
    delta=np.linalg.norm(midpoint-centers,axis=1)/d
    # Risk is a bounded index, not a calibrated probability.
    raw=np.maximum.reduce([scatter/[.009,.017],width/[.018,.029],delta/[.012,.022],[v['od_gap']/.014,0.]])
    risk=np.clip((raw-.55)/1.0,0.,1.)
    if v['low_contrast']:risk=np.maximum(.35,risk)
    # A different view alone must not override a well-supported landmark.
    shift=.6*(midpoint-centers)
    length=np.linalg.norm(shift,axis=1)
    cap=d*np.array([.009,.022])
    shift*=np.minimum(1.,cap/np.maximum(1e-9,length))[:,None]
    new=centers+shift
    if (new[1,0]-new[0,0])*(centers[1,0]-centers[0,0])<=0 or not .19<np.linalg.norm(new[1]-new[0])/d<.72:
        new=centers.copy()
        risk[:]=1.
    return dict(risk=risk.tolist(),scatter=scatter.tolist(),width=width.tolist(),corrected=new.tolist(),
                diameter=d,review=bool(max(risk)>.5),low_contrast=bool(v['low_contrast']))
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    engine=SubmissionCenterDetector()
    lock(ROOT/'views_config.json',dict(code=sha(Path(__file__)),weights=sha(BASIC/'frozen_manifest.json'),views=[list(k) for k in VIEWS],device=engine.device.type))
    items=[(Path(r['image_path']),r['sha256']) for r in jobs()]
    items+=[(PROJECT/'retina_centers'/r['image_path'],r['image_sha256']) for r in teacher()]
    print('Views',engine.device,len(set(y for x,y in items)),flush=True)
    for j,(path,key) in enumerate(items):
        dest=ROOT/'views'/(key+'.json')
        if dest.exists():continue
        assert sha(path)==key,path
        with Image.open(path) as im:v=infer(engine,np.asarray(im.convert('RGB')))
        save(dest,v)
        if j%40==0:print(j,path.name,flush=True)
    print('Done')
if __name__=='__main__':main()
