"""Use frozen stage-three detail, not a newly fitted variant."""
from acquire import H,DD,get,save,lock,sha
import sys,time
sys.path.insert(0,str(H.parent/'adaptive_pca_3'))
from predict import verify_model,settings,score_output,Upstream
from phase3 import AdaptivePCA,aligned_quality,REF,Image,threadpool_limits,np,STAGES,cases
from generate import read
from pipeline import Renderer,from_views,load_model
from calibrate import bands,standardized
from concurrent.futures import ProcessPoolExecutor

def pca_score(engine,a,params):
    c=aligned_quality(a,a['center_decision'],REF)
    f=a['fov']
    z=engine.predict(a,c)
    return score_output(z,f,*params)['detail'][f]

def init():
    global renderer,pca,params
    threadpool_limits(1)
    renderer=Renderer(threads=3)
    pca=AdaptivePCA()
    params=settings()

def run_one(job):
    path,id,d=job
    folder=H/'fresh'/id
    if (folder/'stamp.json').exists():
        assert get(folder/'stamp.json')['input']==sha(path)
        return
    with Image.open(path) as f:a=renderer.process(f.convert('RGB'),d)
    score=pca_score(pca,a,params)
    folder.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(folder/'pca.npz',fov=a['fov'],matrix=a['matrix'],centers=a['centers'],pca=score)
    save(folder/'stamp.json',dict(input=sha(path),archive=sha(folder/'pca.npz'),decision=d,version=a['basic_version'],code=sha(__file__)))
def main():
    from views import SubmissionCenterDetector,infer,torch
    assert verify_model()=='detail'
    engine=SubmissionCenterDetector()
    torch.set_num_threads(1)
    models=[]
    start=time.monotonic()
    params=load_model()
    futures=[]
    with ProcessPoolExecutor(4,initializer=init) as pool:
        for row in get(H/'download.json')['rows']:
            if row['role']!='fresh':continue
            p=H/'data'/row['paths'][0]
            if not p.exists():
                print('Missing',p)
                continue
            with Image.open(p) as f:rgb=np.array(f.convert('RGB'))
            v=infer(engine,rgb)
            pts=engine.detect(rgb[:,:,::-1].copy())
            d=from_views(rgb,[pts.od_center,pts.fovea_center],v,models,params,engine.device)
            futures.append(pool.submit(run_one,(p,row['id'],d)))
            for j in futures:
                if j.done() and j.exception():j.result()
        print('All scheduled',len(futures),flush=True)
        for i,j in enumerate(futures,1):
            j.result()
            if i%5==0 or i==1:print('Ready',i,round(time.monotonic()-start),flush=True)
    print('Completed',len(futures))
if __name__=='__main__':main()
