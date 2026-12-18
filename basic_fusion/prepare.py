"""Regenerate alignment, colour and vessel processing before any scoring."""
from pipeline import *
from concurrent.futures import ProcessPoolExecutor
from common import jobs,load_stage
import time
RUN=HOME/'rerun'
def cases():
    items=jobs()
    for id in ('115','081','022','089','035'):
        file=RC/'data/idrid/images'/('IDRiD_'+id+'.jpg')
        items.append(dict(role='geometry_example',image_id='teacher_'+id,image_path=str(file),sha256=sha(file)))
    return items
def centers_for(r,models,params,device):
    src=Path(r['image_path'])
    assert sha(src)==r['sha256']
    v=get(STAGES/'views'/(r['sha256']+'.json'))
    if r['role']=='geometry_example':
        old=get(BASE/'basic_center_comparison/predictions'/(r['sha256']+'.json'))
        points=old['original']
    else:
        points=load_stage(r)['centers'].tolist()
    d=base(points,v,*Image.open(src).size)
    if d['stage']['risk'][1]<.5:return decide(d,None,params)
    with Image.open(src) as f:rgb=np.asarray(f.convert('RGB'))
    return from_views(rgb,points,v,models,params,device)
def init():
    global renderer
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    renderer=Renderer(threads=3)
def render(r):
    dest=RUN/'prepared'/r['image_id']
    coord=RUN/'centers'/(r['image_id']+'.json')
    identity=dict(design=sha(RUN/'protocol.json'),coordinates=sha(coord))
    if (dest/'metadata.json').exists():
        meta=get(dest/'metadata.json')
        assert meta['identity']==identity and sha(dest/'stages.npz')==meta['stages_sha256']
        return
    assert sha(r['image_path'])==r['sha256']
    with Image.open(r['image_path']) as f:img=f.convert('RGB')
    out=renderer.process(img,get(coord))
    write_stage(dest,out,r['sha256'],identity)
def main():
    from views import torch
    from collections import Counter
    torch.set_num_threads(1)
    models=[]
    params=load_model()
    todo=cases()
    lock(RUN/'protocol.json',dict(mode='full',baseline='previous pilot, quality, robust, both and conservative',
        scoring='unchanged model weights, previously locked thresholds first. Separate recalibration on 32+32 normals. Same photos, full aligned FOV and shared-field sensitivity.',
        recipe={p.name:sha(p) for p in [HOME/'pipeline.py',Path(__file__),CF/'fusion.py',CF/'anatomy.npz',STAGES/'design_ready.json',STAGES/'quality_reference.json',STAGES/'calibration.json',BASIC/'frozen_manifest.json']},
        rows=[dict(id=r['image_id'],sha=r['sha256'],role=r['role']) for r in todo]))
    # Start CPU rendering immediately. Only high-risk cases need additional GPU inference.
    start=time.monotonic()
    stat=Counter()
    with ProcessPoolExecutor(max_workers=5,initializer=init) as pool:
        work=[]
        for i,r in enumerate(todo):
            coord=RUN/'centers'/(r['image_id']+'.json')
            if not coord.exists():
                d=centers_for(r,models,params,'cuda')
                save(coord,d)
            else:d=get(coord)
            stat[(r['role'],d['status'])]+=1
            work.append(pool.submit(render,r))
            if i==5 or i%40==39:print('coordinates',i+1,'elapsed',round(time.monotonic()-start),flush=True)
            for j in work:
                if j.done() and j.exception():j.result()
        print('Decisions',stat,flush=True)
        for i,j in enumerate(work,1):
            j.result()
            if i%10==0 or i==1:print('prepared',i,'elapsed',round(time.monotonic()-start),flush=True)
    print('Complete',len(todo))
if __name__=='__main__':main()
