"""Five-fold development-only selection of the learned positional prior."""
from pathlib import Path
import csv,json,sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from retina_centers.position_prior import features,fit_position_model,MODEL_PATH
from retina_centers.fovea import locate_fovea,prepare_appearance


def main():
    cv2.setNumThreads(2)
    rows=[r for r in csv.DictReader(Path('data/idrid/annotations.csv').open(encoding='utf-8-sig')) if r['split']=='development']
    items=[];x=[];y=[]
    for row in rows:
        data=np.load(Path('work/arcade_cache')/(row['image_id']+'.npz'))
        image=data['image'];mask=data['mask'];result=json.loads(str(data['result_json']))
        sx,sy=result['image_size'][0]/image.shape[1],result['image_size'][1]/image.shape[0]
        ys,xs=np.nonzero(mask);r=min(xs.max()-xs.min(),ys.max()-ys.min())/2
        center=((xs.max()+xs.min())/2,(ys.max()+ys.min())/2)
        od=((result['od_center'][0]+.5)/sx-.5,(result['od_center'][1]+.5)/sy-.5)
        side=1 if od[0]<center[0] else -1
        gx=(float(row['fovea_x'])+.5)/sx-.5;gy=(float(row['fovea_y'])+.5)/sy-.5
        x.append(features(od,center,r,side));y.append([side*(gx-od[0])/r,(gy-od[1])/r])
        items.append(dict(row=row,image=image,mask=mask,density=data['vessel_density'],result=result,sx=sx,sy=sy,radius=r,center=center,od=od,side=side))
    x=np.asarray(x);y=np.asarray(y)
    indices=np.random.default_rng(2026).permutation(len(rows));folds=np.empty(len(rows),int);folds[indices]=np.arange(len(rows))%5
    models={k:fit_position_model(x[folds!=k],y[folds!=k]) for k in range(5)}
    settings=[(s,w) for s in [1.,1.5,2.] for w in [.25,.40,.55]]
    errors={f'{s}_{w}':[] for s,w in settings};records=[]
    for index,item in enumerate(items):
        image=item['image'];mask=item['mask'];r=item['radius'];od=item['od'];side=item['side']
        green=image[:,:,1].astype(np.float32)/255
        closed=cv2.morphologyEx(green,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
        interior=mask&(cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)>r*.12)
        appearance=prepare_appearance(closed,interior,od,r);model=models[int(folds[index])]
        record=dict(image_id=item['row']['image_id'],fold=int(folds[index]),variants={})
        target=np.array([float(item['row']['fovea_x']),float(item['row']['fovea_y'])])
        for scale,strength in settings:
            f=locate_fovea(closed,item['density'],interior,od,r,side,appearance=appearance,
                           position_model=model,field_center=item['center'],prior_scale=scale,prior_strength=strength)
            point=[(f['x']+.5)*item['sx']-.5,(f['y']+.5)*item['sy']-.5]
            label=f'{scale}_{strength}';error=float(np.linalg.norm(np.array(point)-target));errors[label].append(error)
            record['variants'][label]=dict(point=point,error=error)
        records.append(record)
        if (index+1)%20==0:print('OOF scored',index+1,'/',len(rows),flush=True)
    scored=[]
    for (scale,strength) in settings:
        label=f'{scale}_{strength}';a=np.array(errors[label]);stats=dict(label=label,scale=scale,strength=strength,mean=float(a.mean()),median=float(np.median(a)),p90=float(np.percentile(a,90)),maximum=float(a.max()))
        scored.append(stats);print(stats,flush=True)
    best=min(scored,key=lambda s:s['mean'])
    model=fit_position_model(x,y)
    model.update(prior_scale=best['scale'],prior_strength=best['strength'],training_split='development',training_ids=[r['image_id'] for r in rows],cv_seed=2026,cv_folds=5,cv_results=scored,
                 training_records_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
    MODEL_PATH.parent.mkdir(exist_ok=True);MODEL_PATH.write_text(json.dumps(model,indent=2),encoding='utf8')
    Path('work/position_oof.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    print('selected',best,flush=True)


if __name__=='__main__':main()
