"""Development-only comparison and frozen regression of arcade + calibration + fine.

Arcade coarse points are reused from v4; unchanged v3 OD coordinates are reused.
Neither image identifiers nor annotation points enter the inference stages.
"""
import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from retina_centers.detector import DetectionResult,read_image,write_image
from retina_centers.position_prior import load_position_model,fit_calibration_model
from retina_centers.postprocess import postprocess_fovea
from retina_centers.__main__ import prediction_row
from retina_centers.reporting import overlay,write_csv,write_evaluation_report

EXPERIMENT=Path('results/combination_123')
MODEL=Path('retina_centers/models/fovea_position_123.json')


def read(path):
    rows=list(csv.DictReader(Path(path).open(encoding='utf-8-sig')))
    assert len(rows)==len({r['image_id'] for r in rows})
    return rows


def geometry(row):
    od=np.array([float(row['od_x']),float(row['od_y'])])
    point=np.array([float(row['fovea_x']),float(row['fovea_y'])])
    radius=float(row['estimated_fov_diameter'])/2
    return od,point,radius,1 if point[0]>od[0] else -1


def stats(errors):
    a=np.asarray(errors)
    return dict(mean_px=float(a.mean()),median_px=float(np.median(a)),p90_px=float(np.percentile(a,90)),max_px=float(a.max()))


def development():
    rows=[r for r in read('data/idrid/annotations.csv') if r['split']=='development']
    assert len(rows)==83
    base={r['image_id']:r for r in read('results/development_v3/predictions.csv')}
    arcade={r['image_id']:r for r in read('results/development_v4/predictions.csv')}
    model=load_position_model();ridge=model['calibration']['ridge']
    offsets={k:[] for k in ['base','arcade']};targets=[]
    for r in rows:
        name=r['image_id'];od,point,radius,side=geometry(base[name])
        target=np.array([float(r['fovea_x']),float(r['fovea_y'])])
        targets.append((target-od)*[side,1]/radius)
        for label,predictions in [('base',base),('arcade',arcade)]:
            oo,p,rr,ss=geometry(predictions[name]);np.testing.assert_array_equal(od,oo)
            assert rr==radius and ss==side
            offsets[label].append((p-od)*[side,1]/radius)
    offsets={k:np.asarray(v) for k,v in offsets.items()};targets=np.asarray(targets)
    idx=np.random.default_rng(2026).permutation(len(rows));folds=np.empty(len(rows),int);folds[idx]=np.arange(len(rows))%5
    methods=['combined_23','arcade_refine_13','triple_direct','triple_refit']
    errors={k:[] for k in methods};records=[];start=time.perf_counter()
    fold_models={}
    for fold in range(5):
        train=folds!=fold
        fold_models[fold]={label:fit_calibration_model(offsets[label][train],targets[train],ridge) for label in offsets}
    for i,r in enumerate(rows):
        name=r['image_id'];image=read_image(Path('data/idrid')/r['image_path'])
        od,base_point,radius,side=geometry(base[name]);_,arcade_point,_,_=geometry(arcade[name])
        target=np.array([float(r['fovea_x']),float(r['fovea_y'])]);record=dict(image_id=name,fold=int(folds[i]),variants={})
        for method in methods:
            local=copy.deepcopy(model)
            local['calibration']=fold_models[int(folds[i])]['arcade' if method=='triple_refit' else 'base']
            point=base_point if method=='combined_23' else arcade_point
            mode='refine' if method=='arcade_refine_13' else 'combined'
            final,detail,_=postprocess_fovea(image,od,point,radius,side,mode,local)
            error=float(np.linalg.norm(np.array(final)-target));errors[method].append(error)
            record['variants'][method]=dict(point=final,error_px=error,refinement_applied=detail['refinement_applied'])
        records.append(record)
        if (i+1)%15==0:print('Development OOF',i+1,'/83',round(time.perf_counter()-start,1),'s',flush=True)
    scores={k:stats(v) for k,v in errors.items()}
    # Select the way to combine 1+2+3 before any validation results are computed.
    selected=min(['triple_direct','triple_refit'],key=lambda k:scores[k]['mean_px'])
    final=copy.deepcopy(model)
    final['calibration']=fit_calibration_model(offsets['arcade'],targets,ridge) if selected=='triple_refit' else model['calibration']
    final.update(experiment='priority_1_2_3',triple_variant=selected,training_split='development',
                 training_ids=[r['image_id'] for r in rows],development_scores=scores,
                 selection_rule='Choose smaller OOF mean between direct and arcade-refitted calibration; unchanged ridge/fine/arcade settings',
                 base_model_sha256=hashlib.sha256(Path('retina_centers/models/fovea_position_v5.json').read_bytes()).hexdigest())
    MODEL.write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding='utf8')
    EXPERIMENT.mkdir(parents=True,exist_ok=True)
    (EXPERIMENT/'development_oof.json').write_text(json.dumps(dict(scores=scores,selected_triple=selected,records=records),ensure_ascii=False,indent=2),encoding='utf8')
    for label,score in scores.items():print(label,score,flush=True)
    print('Frozen triple selection:',selected,flush=True)


def regression():
    model=load_position_model(MODEL)
    annotations=Path('data/idrid/annotations.csv');all_rows=read(annotations)
    assert set(model['training_ids'])=={r['image_id'] for r in all_rows if r['split']=='development'}
    for split in ['development','validation']:
        rows=[r for r in all_rows if r['split']==split]
        arcade={r['image_id']:r for r in read(f'results/{split}_v4/predictions.csv')}
        output=Path(f'results/{split}_123');output.mkdir(parents=True,exist_ok=True)
        records=[];payloads=[];start=time.perf_counter()
        for i,truth in enumerate(rows):
            name=truth['image_id'];a=arcade[name];image=read_image(annotations.parent/truth['image_path'])
            od,coarse,radius,side=geometry(a)
            # No annotations or image identifiers enter postprocessing.
            point,detail,_=postprocess_fovea(image,od,coarse,radius,side,'combined',model)
            result=DetectionResult(tuple(od),tuple(point),float(a['estimated_od_radius']),radius*2,
                                   float(a['od_response_score']),float(a['fovea_response_score']),
                                   a['review_reasons'].split(';') if a['review_reasons'] else [],(image.shape[1],image.shape[0]))
            row=prediction_row(name,annotations.parent/truth['image_path'],result)
            row.update(fovea_method='triple',arcade_applied=a['arcade_applied'],
                       calibration_applied=detail['calibration_applied'],refinement_applied=detail['refinement_applied'],
                       calibration_movement_px=detail['calibration_movement_px'],refinement_movement_px=detail['refinement_movement_px'],
                       overlay_path=f'overlays/{name}.jpg',base_prediction_version='v4_arcade')
            write_image(output/row['overlay_path'],overlay(image,result,truth))
            for key,pred in [('od',od),('fovea',point)]:
                target=np.array([float(truth[key+'_x']),float(truth[key+'_y'])]);error=float(np.linalg.norm(target-pred))
                row.update({f'gt_{key}_x':target[0],f'gt_{key}_y':target[1],f'{key}_error_px':error,
                            f'{key}_error_fov':error/(radius*2),f'{key}_error_diagonal':error/np.hypot(*result.image_size)})
            records.append(row)
            payloads.append(dict(image_id=name,status='ok',method_version='v5',fovea_method='triple',
                                 position_adjustment=detail,arcade_applied=a['arcade_applied'].lower()=='true',**result.to_dict()))
            if (i+1)%25==0:print(split,i+1,'/',len(rows),round(time.perf_counter()-start,1),'s',flush=True)
        write_csv(output/'predictions.csv',records)
        (output/'predictions.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in payloads),encoding='utf8')
        s=write_evaluation_report(output,records,split=split,seconds=time.perf_counter()-start,source=annotations,
                                  max_dimension=768,fovea_method='triple',reused_upstream=str(Path(f'results/{split}_v4/predictions.csv').resolve()),elapsed_scope='single_triple_downstream_with_overlays')
        print(split,'TRIPLE',s['fovea'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['development','regression'])
    args=parser.parse_args();cv2.setNumThreads(2)
    development() if args.phase=='development' else regression()
