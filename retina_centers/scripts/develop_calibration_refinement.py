"""OOF selection of relative-position calibration and original-image refinement."""
from pathlib import Path
import csv,json,sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from retina_centers.detector import read_image
from retina_centers.position_prior import fit_calibration_model,calibrate_point,MODEL_PATH
from retina_centers.fine_localization import refine_fovea


def stats(errors):
    a=np.asarray(errors)
    return dict(mean=float(a.mean()),median=float(np.median(a)),p90=float(np.percentile(a,90)),maximum=float(a.max()))


def main():
    cv2.setNumThreads(2)
    rows=[r for r in csv.DictReader(Path('data/idrid/annotations.csv').open(encoding='utf-8-sig')) if r['split']=='development']
    original={r['image_id']:r for r in csv.DictReader(Path('results/development_v3/predictions.csv').open(encoding='utf-8-sig'))}
    coarse=[];targets=[];geometries=[]
    for row in rows:
        p=original[row['image_id']];od=np.array([float(p['od_x']),float(p['od_y'])]);fv=np.array([float(p['fovea_x']),float(p['fovea_y'])]);radius=float(p['estimated_fov_diameter'])/2;side=1 if fv[0]>od[0] else -1
        g=np.array([float(row['fovea_x']),float(row['fovea_y'])])
        coarse.append((fv-od)/radius*np.array([side,1]));targets.append((g-od)/radius*np.array([side,1]));geometries.append((od,fv,radius,side,g))
    coarse=np.asarray(coarse);targets=np.asarray(targets)
    idx=np.random.default_rng(2026).permutation(len(rows));folds=np.empty(len(rows),int);folds[idx]=np.arange(len(rows))%5
    candidates=[];oof_points={}
    for ridge in [.03,.2,1.]:
        points=[];errors=[]
        for i,geometry in enumerate(geometries):
            od,fv,radius,side,g=geometry;train=folds!=folds[i]
            model=fit_calibration_model(coarse[train],targets[train],ridge)
            point,_=calibrate_point(model,fv,od,radius,side);points.append(point);errors.append(np.linalg.norm(np.array(point)-g))
        result=dict(ridge=ridge,**stats(errors));candidates.append(result);oof_points[ridge]=points;print('calibration CV',result,flush=True)
    best=min(candidates,key=lambda x:x['mean']);selected=oof_points[best['ridge']]
    labels=['baseline','learned']+[f'{prefix}_{blend}' for prefix in ['refine','combined'] for blend in [.25,.5,1.]]
    errors={key:[] for key in labels};records=[]
    for i,(row,geometry) in enumerate(zip(rows,geometries)):
        od,base,radius,side,gt=geometry;learned=np.array(selected[i]);image=read_image(Path('data/idrid')/row['image_path'])
        record=dict(image_id=row['image_id'],fold=int(folds[i]),variants={})
        points={'baseline':base.tolist(),'learned':learned.tolist()}
        for prefix,point in [('refine',base),('combined',learned)]:
            refined=refine_fovea(image,point,radius,blend=1.)
            proposal=np.asarray(refined['point'])
            for blend in [.25,.5,1.]:points[f'{prefix}_{blend}']=((1-blend)*point+blend*proposal).tolist()
            record[prefix+'_diagnostics']={k:v for k,v in refined.items() if k not in {'patch','response'}}
        for label,point in points.items():
            error=float(np.linalg.norm(np.asarray(point)-gt));errors[label].append(error);record['variants'][label]=dict(point=point,error=error)
        records.append(record)
        if (i+1)%15==0:print('refined OOF',i+1,'/',len(rows),flush=True)
    results={label:stats(errors[label]) for label in labels}
    for label,value in results.items():print(label,value,flush=True)
    best_refine=min([x for x in labels if x.startswith('refine_')],key=lambda x:results[x]['mean'])
    best_combined=min([x for x in labels if x.startswith('combined_')],key=lambda x:results[x]['mean'])
    selected_label=min(['baseline','learned',best_refine,best_combined],key=lambda x:results[x]['mean'])
    selected_method=selected_label.split('_')[0]
    model=json.loads(MODEL_PATH.read_text(encoding='utf8'))
    model.update(calibration=fit_calibration_model(coarse,targets,best['ridge']),calibration_cv=candidates,
                 refinement_blend_baseline=float(best_refine.split('_')[1]),
                 refinement_blend_learned=float(best_combined.split('_')[1]),
                 selected_method=selected_method,development_ablation=results,
                 development_selection='five-fold OOF calibration; refinement settings selected on OOF coarse centers',
                 training_split='development',training_ids=[r['image_id'] for r in rows])
    MODEL_PATH.write_text(json.dumps(model,indent=2),encoding='utf8')
    Path('work/calibration_refinement_oof.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    print('SELECTED',selected_method,'refine blends',model['refinement_blend_baseline'],model['refinement_blend_learned'],flush=True)


if __name__=='__main__':main()
