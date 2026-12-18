"""Inspect zero-overlap cases and summarize which annotations are missed."""
from predict import *
from generate import read
from score import RESULTS,ex
from scipy.ndimage import find_objects,label
import csv
def main():
    k=verify_model()
    q,noise=settings()
    rows=[r for group in ['lesion_dev','lesion_confirm'] for r in get(RESULTS/(group+'.json'))]
    targets={r['image_id']:r for r in jobs()}
    dd={r['image_id']:r for r in get(DD/'protocol.json')['rows']}
    notes=[]
    for r in rows:
        if not r['stats'][k]['miss']:continue
        id=r['id']
        rec=targets[id]
        data=read(rec)
        f=data['fov']
        gt=ex.truth(dd[id],data['matrix'],f)[0]
        y=np.logical_or.reduce(list(gt.values()))
        active=[t for t,v in gt.items() if v.any()]
        ratios=np.zeros(f.shape,'f')
        ratios[f]=scores(data,noise)[k]/q[k]
        pred=ratios>1
        assert not (pred&y).any() and y.sum()==r['gt']
        components,n=label(y,np.ones((3,3)))
        sizes=np.bincount(components.ravel())[1:]
        biggest=np.argmax(sizes)+1
        yy,xx=np.nonzero(components==biggest)
        cy,cx=int(np.median(yy)),int(np.median(xx))
        start=lambda target,length:max(0,min(target-64,length-128))
        sy,sx=start(cy,f.shape[0]),start(cx,f.shape[1])
        patch=np.s_[sy:sy+128,sx:sx+128]
        a,c=get_input(rec)
        folder=OUT/'gallery'/id/'miss'
        folder.mkdir(exist_ok=True,parents=True)
        original=c['rgb'][patch].copy()
        marked=np.uint8(original*.6)
        marked[y[patch]]=[48,232,225]
        marked[pred[patch]]=[255,113,54]
        for name,img in [('input',original),('mask',marked),('score',heat(ratios,f)[patch])]:
            Image.fromarray(img).save(folder/(name+'.png'))
        notes.append(dict(id=id,group=r['role'],types='+'.join(active),pixels=r['gt'],components=n,largest=int(sizes.max()),
                          peak_on_truth=float(ratios[y].max()),field_candidates=int(pred.sum()),
                          repair_overlap=float(a['repair_mask'][y].mean()),outside_support=int((~data['valid']&y[f]).sum())))
    notes.sort(key=lambda r:-r['pixels'])
    save(RESULTS/'missed.json',notes)
    with (RESULTS/'missed.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(notes[0]))
        w.writeheader()
        w.writerows(notes)
    print('Zero hit photos',len(notes))
    for row in notes:print(row['id'],row['types'],row['pixels'],row['largest'],round(row['peak_on_truth'],3),round(row['repair_overlap'],2),row['outside_support'])
if __name__=='__main__':main()
