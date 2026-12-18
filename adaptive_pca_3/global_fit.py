"""Reuse the exact second-stage robust global fit on the chosen base canvas."""
from inputs import *
from background import Background
import time

CACHE=OUT/'global_cache'
def signature(r):
    return dict(base=sha(MANIFEST),upstream=sha(RUN/'prepared'/r['image_id']/'metadata.json'),code=sha(__file__))

def cached(r,f):
    folder=CACHE/r['image_id']
    cfg=get(folder/'stamp.json')
    assert cfg['identity']==signature(r) and cfg['weights']==sha(folder/'rgb.npy')
    rgb=np.zeros((*f.shape,3),'f')
    rgb[f]=np.load(folder/'rgb.npy')
    return rgb

def main():
    threadpool_limits(limits=1)
    verify_assets(True)
    model=Background()
    start=time.monotonic()
    for i,r in enumerate(cases(),1):
        folder=CACHE/r['image_id']
        folder.mkdir(exist_ok=True,parents=True)
        if not (folder/'stamp.json').exists():
            a,c=get_input(r)
            f=a['fov']
            bg=model.fit(c['rgb'],c['weights'],c['geometry'])
            np.save(folder/'rgb.npy',bg[f])
            save(folder/'stamp.json',dict(identity=signature(r),weights=sha(folder/'rgb.npy')))
        if i==1 or i%30==0:print('Global fit',i,round(time.monotonic()-start,1))
    print('Done',i)
if __name__=='__main__':main()
