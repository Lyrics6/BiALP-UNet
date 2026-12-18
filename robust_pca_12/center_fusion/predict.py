"""Example: python predict.py --image ... --output new. No cached test predictions are needed."""
from fusion import *
from opinions import augmented
from views import infer,SubmissionCenterDetector
import torch,argparse
def predict(rgb,engine,params,experts):
    p=engine.detect(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    pts=[list(p.od_center),list(p.fovea_center)]
    v=infer(engine,rgb)
    h,w=rgb.shape[:2]
    d=base(pts,v,w,h)
    if d['stage']['risk'][1]<.5:
        result=dict(previous=d['points'][1],od=d['points'][0],auto=d['points'][1],proposed=d['points'][1],
                    status='retain',reason='stable')
    else:
        d=arcades(rgb,d)
        if not experts:experts.extend(expert_models(engine.device))
        aug=augmented(rgb,experts,d['radius'])
        result=combine(d,aug,params)
    result.update(diameter=2*d['radius'],original=pts,risk=d['stage']['risk'],device=engine.device.type)
    return result
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--image',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=OUT/'new')
    ap.add_argument('--device',choices=['cpu','cuda'])
    args=ap.parse_args()
    torch.set_num_threads(2)
    engine=SubmissionCenterDetector(device=args.device)
    params=load_model()
    sig=sha(args.image)
    with Image.open(args.image) as im:rgb=np.array(im.convert('RGB'))
    result=predict(rgb,engine,params,[])
    result['input_sha256']=sig
    target=args.output/(sig[:16]+'.json')
    lock(target,result)
    print(target,result['status'],'auto',result['auto'],'proposed',result['proposed'])
if __name__=='__main__':main()
