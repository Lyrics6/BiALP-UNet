"""Compare a few predeclared arcade-axis variants on the cached development set."""
from pathlib import Path
import csv
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from retina_centers.arcades import estimate_arcades
from retina_centers.fovea import locate_fovea,prepare_appearance


def main():
    cv2.setNumThreads(2)
    gt={r['image_id']:r for r in csv.DictReader(Path('data/idrid/annotations.csv').open(encoding='utf-8-sig')) if r['split']=='development'}
    variants=[('baseline',0,'rotate')]+[(f'{s}_{a}',a,s) for s in ['rotate','axis'] for a in [.35,.65,1.]]
    errors={n:[] for n,_,_ in variants};records=[]
    for index,(name,row) in enumerate(gt.items()):
        path=Path('work/arcade_cache')/(name+'.npz')
        if not path.exists():raise RuntimeError(f'Cache incomplete: {name}')
        data=np.load(path);image=data['image'];mask=data['mask'];result=json.loads(str(data['result_json']))
        sx,sy=result['image_size'][0]/image.shape[1],result['image_size'][1]/image.shape[0]
        ox,oy=(result['od_center'][0]+.5)/sx-.5,(result['od_center'][1]+.5)/sy-.5
        yy,xx=np.nonzero(mask);r=min(xx.max()-xx.min(),yy.max()-yy.min())/2
        side=1 if ox<(xx.max()+xx.min())/2 else -1
        interior=mask&(cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)>r*.12)
        green=image[:,:,1].astype(np.float32)/255
        closed=cv2.morphologyEx(green,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
        arcade=estimate_arcades(data['strength'],(ox,oy),r,side)
        appearance=prepare_appearance(closed,interior,(ox,oy),r)
        record={'image_id':name,'arcade':arcade,'variants':{}}
        for label,blend,strategy in variants:
            f=locate_fovea(closed,data['vessel_density'],interior,(ox,oy),r,side,arcade,blend,strategy,appearance)
            point=((f['x']+.5)*sx-.5,(f['y']+.5)*sy-.5)
            error=float(np.linalg.norm(np.array(point)-[float(row['fovea_x']),float(row['fovea_y'])]))
            errors[label].append(error)
            record['variants'][label]={'point':point,'error':error,'angle':f['angle_used_degrees']}
            if label=='baseline':np.testing.assert_allclose(point,result['fovea_center'],atol=1e-6)
        records.append(record)
        if (index+1)%20==0:print('checked',index+1,'/',len(gt),flush=True)
    Path('work/arcade_development.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    print('accepted',sum(r['arcade']['accepted'] for r in records),'/',len(records))
    for label,_,_ in variants:
        a=np.asarray(errors[label]);print(label,'mean',round(a.mean(),2),'median',round(float(np.median(a)),2),'p90',round(float(np.percentile(a,90)),2),'>285',int((a>285).sum()))


if __name__=='__main__':main()
