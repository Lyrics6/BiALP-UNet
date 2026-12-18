"""Restore pre-protection masks without modifying any of its artifacts."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.chdir(HERE.parents[1])
sys.path.insert(0,str(HERE.parent/'experiments65'))
from verify65 import *
from predict64 import network,pred
from inputs63 import read_rgb,canvas
from infer63 import setup
import torch
CACHE651=HERE/'cache'
CACHE651.mkdir(exist_ok=True)
orig={x['id']:x for x in table(RELEASE/'photos.csv') if x['arm']=='joint'}
def restore(r):
    k=r['key']
    if r['role']=='TJ':return
    target=CACHE651/(k+'.png')
    if target.exists():return
    src=cached(r)
    choices=selected(maps(r),context(*src),src[2])
    old,_=old_mask(r)
    base=old|native(final_masks(**inputs(r))[0]['balanced','ABC'],old.shape)
    full=base|native(choices['joint'],base.shape)
    assert int(full.sum())==int(orig[k]['tp'])+int(orig[k]['fp']),k
    Image.fromarray(np.uint8(full)*255).save(target,compress_level=2)
def teacher():
    setup()
    nets=[network(i) for i in range(1,6)]
    for r in table('teacher65/展示结果/03_老师病灶15张.csv'):
        k=r['image']
        target=CACHE651/(k+'.npy')
        if target.exists():continue
        rgb=read_rgb(Path('retina_centers/data/idrid/images')/(k+'.jpg'))
        _,valid,(l,t,w,h)=features(rgb)
        z=canvas(rgb,np.load(OUT/'normal_pca.npz')['matrix'])
        pix=torch.from_numpy(z).cuda()[None]
        heat=torch.stack([pred(net,pix) for net in nets]).mean(0)
        heat=(heat*255).round().byte().cpu().numpy()[0,t:t+h,l:l+w]
        heat[~valid.astype(bool)]=0
        np.save(target,heat)
if __name__=='__main__':
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(3) as pool:
        for i,_ in enumerate(pool.map(restore,TEST65),1):
            if i%30==0:print('restore',i)
    print('external done')
    teacher()
    print('teacher heat maps done')
