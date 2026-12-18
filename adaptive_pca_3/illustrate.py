"""Reconstruction and label overlays for a fixed example and diverse development cases."""
from predict import *
from score import RESULTS,ex
from generate import read
from global_fit import cached
from calibrate import load_calibration,standardized,bands
GALLERY=OUT/'gallery'

def main():
    threadpool_limits(1)
    sel=verify_model()
    q,noise=settings()
    dev=get(RESULTS/'lesion_dev.json')
    diff=lambda r:r['stats'][sel]['dice']-r['stats']['baseline']['dice']
    missed=[r for r in dev if r['stats'][sel]['miss']]
    examples=[('老师的 081，只有中心标注','teacher_081'),('开发图中改善最多',max(dev,key=diff)['id']),
              ('开发图中下降最多',min(dev,key=diff)['id'])]
    if missed:examples.append(('未命中图中标注面积最大',max(missed,key=lambda r:r['gt'])['id']))
    records={r['image_id']:r for r in cases()}
    dd={r['image_id']:r for r in get(DD/'protocol.json')['rows']}
    model=AdaptivePCA()
    oldq,oldn=load_calibration()
    pages=[]
    for label,id in examples:
        r=records[id]
        a,c=get_input(r)
        f=a['fov']
        out=model.predict(a,c,cached(r,f))
        ratio=score_output(out,f,q,noise)[sel]
        old=read_new(r)
        before=np.zeros(f.shape,'f')
        before[f]=standardized(old['both'],'both',bands(f),f,oldn)/oldq['both']
        assert np.allclose(scores(read(r),noise)[sel]/q[sel],ratio[f])
        folder=GALLERY/id
        folder.mkdir(exist_ok=True,parents=True)
        y,x=np.nonzero(f)
        crop=np.s_[min(y):max(y)+1,min(x):max(x)+1]
        def draw(filename,array):
            img=np.rint(np.clip(array,0,255)).astype('uint8')
            img[~f]=0
            Image.fromarray(img[crop]).save(folder/(filename+'.png'))
        draw('input',c['rgb'])
        draw('local',out['local'])
        draw('background',out['background'])
        draw('mix',cv2.applyColorMap(np.uint8(out['global_weight']*255),cv2.COLORMAP_VIRIDIS)[:,:,::-1])
        draw('before',heat(before,f))
        draw('after',heat(ratio,f))
        row=dict(id=id,label=label)
        if id in dd:
            gt=np.logical_or.reduce(list(ex.truth(dd[id],a['matrix'],f)[0].values()))
            row.update(**{k:next(d for d in dev if d['id']==id)['stats'][k]['dice'] for k in (sel,'baseline')})
            for name,candidate in [('old',before>1),('new',ratio>1)]:
                panel=np.uint8(c['rgb']*.48)
                panel[gt&~candidate]=[48,232,225]
                panel[candidate&~gt]=[255,113,54]
                panel[gt&candidate]=[255,255,255]
                draw(name,panel)
        pages.append(row)
        print(id)
    save(GALLERY/'index.json',pages)
if __name__=='__main__':main()
