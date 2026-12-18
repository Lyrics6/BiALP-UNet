"""Evaluate unchanged-v3 upstream outputs with three new downstream variants.

The OD and baseline coarse fovea stages are reused exactly, saving repeated
inference. Postprocessing receives images and predictions only, never GT points.
"""
from pathlib import Path
import csv,json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from retina_centers.detector import read_image,write_image,DetectionResult
from retina_centers.postprocess import postprocess_fovea
from retina_centers.position_prior import load_position_model
from retina_centers.reporting import overlay,write_csv,write_evaluation_report
from retina_centers.__main__ import prediction_row


def main():
    cv2.setNumThreads(2)
    model=load_position_model();selected=model['selected_method']
    annotations=Path('data/idrid/annotations.csv')
    rows=list(csv.DictReader(annotations.open(encoding='utf-8-sig')))
    assert set(model['training_ids'])=={r['image_id'] for r in rows if r['split']=='development'}
    base={r['image_id']:r for r in csv.DictReader(Path('results/centers_all_413_v3.csv').open(encoding='utf-8-sig'))}
    methods=['learned','refine','combined']
    for split in ['development','validation']:
        jobs=[r for r in rows if r['split']==split]
        outputs={m:Path('results')/(split+'_v5' if m==selected else split+'_v5_'+m) for m in methods}
        records={m:[] for m in methods};payloads={m:[] for m in methods}
        for p in outputs.values():p.mkdir(parents=True,exist_ok=True)
        start=time.perf_counter()
        for i,truth in enumerate(jobs):
            name=truth['image_id'];a=base[name]
            image=read_image(annotations.parent/truth['image_path'])
            od=(float(a['od_x']),float(a['od_y']));coarse=(float(a['fovea_x']),float(a['fovea_y']))
            radius=float(a['estimated_fov_diameter'])/2;side=1 if coarse[0]>od[0] else -1
            for method in methods:
                # Deliberately pass no annotation values into this stage.
                point,detail,_=postprocess_fovea(image,od,coarse,radius,side,method,model)
                result=DetectionResult(od,tuple(point),float(a['estimated_od_radius']),radius*2,
                                       float(a['od_response_score']),float(a['fovea_response_score']),
                                       a['review_reasons'].split(';') if a['review_reasons'] else [],
                                       (image.shape[1],image.shape[0]))
                row=prediction_row(name,annotations.parent/truth['image_path'],result)
                row.update(fovea_method=method,arcade_applied=False,
                           calibration_applied=detail['calibration_applied'],refinement_applied=detail['refinement_applied'],
                           calibration_movement_px=detail['calibration_movement_px'],refinement_movement_px=detail['refinement_movement_px'],
                           overlay_path=f'overlays/{name}.jpg',base_prediction_version='v3')
                write_image(outputs[method]/row['overlay_path'],overlay(image,result,truth))
                for key,pred in [('od',od),('fovea',point)]:
                    target=np.array([float(truth[key+'_x']),float(truth[key+'_y'])]);error=float(np.linalg.norm(target-pred))
                    row.update({f'gt_{key}_x':target[0],f'gt_{key}_y':target[1],f'{key}_error_px':error,
                                f'{key}_error_fov':error/(radius*2),f'{key}_error_diagonal':error/np.hypot(*result.image_size)})
                records[method].append(row)
                payloads[method].append(dict(image_id=name,status='ok',method_version='v5',fovea_method=method,
                                             calibration_applied=detail['calibration_applied'],refinement_applied=detail['refinement_applied'],**result.to_dict()))
            if (i+1)%25==0:print(split,i+1,'/',len(jobs),'elapsed',round(time.perf_counter()-start,1),flush=True)
        for method in methods:
            output=outputs[method];write_csv(output/'predictions.csv',records[method])
            (output/'predictions.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in payloads[method]),encoding='utf8')
            s=write_evaluation_report(output,records[method],split=split,seconds=time.perf_counter()-start,
                                       source=annotations,max_dimension=768,fovea_method=method,
                                       reused_upstream=str(Path('results/centers_all_413_v3.csv').resolve()),
                                       elapsed_scope='joint_three_variants_with_overlays')
            print(split,method,s['fovea'],flush=True)
    print('selected preset',selected,flush=True)


if __name__=='__main__':main()
