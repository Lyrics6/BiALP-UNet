from learn import *
import infer as old, pca_bridge as bridge
from views import SubmissionCenterDetector,infer

def decisions():
    assert bridge.verify_model()=='detail'
    torch.set_num_threads(1)
    engine=SubmissionCenterDetector()
    models=[]
    params=bridge.load_model()
    start=time.monotonic()
    for i,r in enumerate(get(H/'fit_all.json')['rows'],1):
        dest=ROOT/'training'/r['image_id']/'decision.json'
        if dest.exists():
            assert get(dest)['source']==r['sha256']
            continue
        p=r['image_path']
        assert sha(p)==r['sha256']
        with Image.open(p) as f:rgb=np.array(f.convert('RGB'))
        v=infer(engine,rgb)
        pts=engine.detect(rgb[:,:,::-1].copy())
        d=bridge.from_views(rgb,[pts.od_center,pts.fovea_center],v,models,params,engine.device)
        dest.parent.mkdir(exist_ok=True,parents=True)
        save(dest,dict(source=r['sha256'],decision=d))
        if i%20==0 or i==1:print(i,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':decisions()
