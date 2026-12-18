"""Automatic-center, same-input comparison. No manual landmark experiments."""
from pathlib import Path
import sys,os,json,csv
H=Path(__file__).resolve().parent
ROOT=H.parent
os.chdir(ROOT)
sys.path[:0]=[str(ROOT/'lesion_extension'),str(ROOT/'lesion_region_fusion_20261213')]
import methods as m
from evaluate_lesions import canvas
import experiment as ex
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits
threadpool_limits(2)
def inputs(r,fields):
    return {k:r[k] for k in fields}
def main():
    names=['paper3','paper4']
    models={k:m.Method(k) for k in names}
    cuts={k:m.read(m.MODELS/k/'calibration.json')['pixel_scale_q995'] for k in names}
    m.data=inputs
    records=[r for r in m.read(Path('lesion_region_fusion_20261213/protocol.json'))['rows'] if r['role']=='lesion_confirm']
    assert len(records)==40
    with open('stage5/stable56/per_image.csv',encoding='utf-8-sig') as f:
        old={r['id']:r for r in csv.DictReader(f) if r['method']=='balanced_ML' and r['grid']=='aligned'}
    rows=[]
    for r in records:
        rid=r['image_id']
        p=Path('basic_fusion/rerun/prepared')/rid
        meta=m.read(p/'metadata.json')
        assert meta['source_sha256']==r['sha256'] and meta['stages_sha256']==m.digest(p/'stages.npz')
        with np.load(p/'stages.npz') as z:d={k:z[k] for k in ['filled','matrix','fov']}
        f=d['fov']
        pred={};ok={}
        for name,model in models.items():
            result=model.raw(d)
            ok[name]=canvas(result['valid'],True)&f
            pred[name]=canvas((result['score']>cuts[name])&result['valid'],True)&f
        pred['ML']=np.asarray(Image.open(Path('stage5/stable56/masks/aligned')/(rid+'.png')))>0
        ok['ML']=f
        labels,_=ex.truth(r,d['matrix'],f)
        y=np.logical_or.reduce(list(labels.values()))&f
        for region,mask in [('full',f),('common',f & ok['paper3'] & ok['paper4'])]:
            for name,v in pred.items():
                a=v&mask;b=y&mask;t=int((a&b).sum())
                dice=2*t/max(1,int(a.sum()+b.sum())) if b.any() else ''
                if name=='ML' and region=='full':assert abs(float(old[rid]['dice'])-dice)<1e-10,(rid,dice,old[rid]['dice'])
                rows.append(dict(id=rid,region=region,method=name,dice=dice,gt=int(b.sum()),tp=t,fp=int(a.sum())-t,fn=int(b.sum())-t,
                              coverage=float(ok[name].sum()/f.sum()),evaluated=float(mask.sum()/f.sum()),threshold=cuts.get(name,'')))
        if len(rows)%30==0:print(len(rows)//6)
    with (H/'Retina56/report/references.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for region in ['full','common']:
        for name in pred:
            x=[r for r in rows if r['method']==name and r['region']==region and r['dice']!='']
            print(region,name,len(x),np.mean([r['dice'] for r in x]),np.mean([r['coverage'] for r in x]))
if __name__=='__main__':main()
