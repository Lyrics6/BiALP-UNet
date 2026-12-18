"""Regenerate only the 124 baseline fitting normals, using the selected alignment."""
from inputs import *
from concurrent.futures import ProcessPoolExecutor
import time

def init():
    global renderer
    threadpool_limits(limits=1)
    renderer=Renderer(threads=3)

def render(r):
    folder=TRAIN/r['image_id']
    sig=dict(protocol=sha(OUT/'training.json'),coordinates=sha(folder/'decision.json'))
    if (folder/'metadata.json').exists():
        m=get(folder/'metadata.json')
        assert m['identity']==sig and sha(folder/'stages.npz')==m['stages_sha256']
        return
    with Image.open(r['image_path']) as f:out=renderer.process(f.convert('RGB'),get(folder/'decision.json'))
    out['basic_manifest_sha256']=sha(MANIFEST)
    write_stage(folder,out,r['sha256'],sig)

def main():
    from views import SubmissionCenterDetector,infer,torch
    from collections import Counter
    verify_assets(True)
    torch.set_num_threads(1)
    rows=training()
    lock(OUT/'training.json',dict(inputs=sha(OUT/'inputs.py'),source=sha(__file__),base=sha(MANIFEST),
        mode='full',fit=[dict(id=r['image_id'],sha=r['sha256']) for r in rows]))
    params=load_model()
    start=time.monotonic()
    engine=None
    experts=[]
    status=Counter()
    with ProcessPoolExecutor(5,initializer=init) as pool:
        work=[]
        for i,r in enumerate(rows):
            assert sha(r['image_path'])==r['sha256']
            path=TRAIN/r['image_id']/'decision.json'
            if not path.exists():
                old=EXT/'prepared_v6'/r['image_id']
                meta=get(old/'metadata.json')
                assert meta['source_sha256']==r['sha256'] and sha(old/'stages.npz')==meta['stages_sha256']
                assert meta['basic_manifest_sha256']==sha(BASIC/'frozen_manifest.json')
                cache=STAGES/'views'/(r['sha256']+'.json')
                with Image.open(r['image_path']) as f:rgb=np.array(f.convert('RGB'))
                if cache.exists():v=get(cache)
                else:
                    if engine is None:engine=SubmissionCenterDetector()
                    v=infer(engine,rgb)
                with np.load(old/'stages.npz') as z:p=z['centers']
                decision=from_views(rgb,p,v,experts,params,'cuda' if torch.cuda.is_available() else 'cpu')
                save(path,decision)
            status[get(path)['status']]+=1
            work.append(pool.submit(render,r))
            for j in work:
                if j.done() and j.exception():j.result()
            if i%30==0:print('Coordinates',i+1,flush=True)
        print(status,flush=True)
        for i,j in enumerate(work,1):
            j.result()
            if i%10==0 or i==1:print('Ready',i,round(time.monotonic()-start),flush=True)
    print('Completed',len(rows))
if __name__=='__main__':main()
