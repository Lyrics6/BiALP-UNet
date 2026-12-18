"""Replay frozen base on new DDR cases in fold order. No segmentation labels."""
from crossfit import *
import signals as sg
from concurrent.futures import ProcessPoolExecutor
def init():
    global render
    sg.bridge.threadpool_limits(1)
    torch.set_num_threads(1)
    render=sg.bridge.Renderer(threads=3)
def replay(r):
    rid=r['image_id']
    d=HERE/'aligned'/rid
    path=A/'training'/rid/'decision.json' if r['role']=='fit' else H/'fresh'/rid/'stamp.json'
    identity=dict(source=r['sha256'],decision=sha(path),code=sha(__file__))
    if (d/'stamp.json').exists():
        stamp=get(d/'stamp.json')
        assert stamp['identity']==identity and stamp['archive']==sha(d/'input.npz')
        return
    decision=get(path)['decision']
    assert sha(r['image_path'])==r['sha256']
    with Image.open(r['image_path']) as im:
        a=render.process(im.convert('RGB'),decision)
        size=im.size
    c=sg.bridge.aligned_quality(a,decision,sg.bridge.REF)
    d.mkdir(exist_ok=True,parents=True)
    np.savez(d/'input.npz',**{k:a[k] for k in ['matrix','fov','repair_mask','vessel_mask']},**{k:c[k] for k in ['rgb','geometry','geometry_risk','weights']})
    save(d/'stamp.json',dict(identity=identity,shape=list(size),archive=sha(d/'input.npz')))
def fetch(r):
    if r['role'] not in ['fit','fresh']:
        a,c=sg.dt.get_input(r)
        with Image.open(r['image_path']) as im:shape=im.size
        return a,c,shape
    d=HERE/'aligned'/r['image_id']
    meta=get(d/'stamp.json')
    assert meta['identity']['source']==r['sha256'] and meta['identity']['code']==sha(__file__) and meta['archive']==sha(d/'input.npz')
    with np.load(d/'input.npz') as v:
        a={k:v[k] for k in ['matrix','fov','repair_mask','vessel_mask']}
        c={k:v[k] for k in ['rgb','geometry','geometry_risk','weights']}
    return a,c,tuple(meta['shape'])
if __name__=='__main__':
    rows,bins=partition()
    cases={r['image_id']:r for r in rows}
    pending=[r for r in fx.old.cohorts() if r['role']=='fresh']+[cases[rid] for group in bins for rid in group]
    start=time.monotonic()
    with ProcessPoolExecutor(5,initializer=init) as pool:
        for i,_ in enumerate(pool.map(replay,pending),1):
            if i==1 or i%20==0:print('Aligned',i,round(time.monotonic()-start,1))
    print('Complete',len(pending))
