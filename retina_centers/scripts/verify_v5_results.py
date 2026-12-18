"""Verify exported geometry, split isolation and full-pipeline reproducibility."""
import csv
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from retina_centers.detector import CenterDetector,read_image
from retina_centers.position_prior import load_position_model,calibrate_point
from retina_centers.reporting import save_debug


def read(path):
    rows=list(csv.DictReader(Path(path).open(encoding='utf-8-sig')))
    assert len(rows)==len({r['image_id'] for r in rows})
    return {r['image_id']:r for r in rows}


def main():
    cv2.setNumThreads(2)
    truth=read('data/idrid/annotations.csv')
    old=read('results/centers_all_413_v3.csv')
    model=load_position_model()
    development={k for k,r in truth.items() if r['split']=='development'}
    validation=set(truth)-development
    assert len(development)==83 and len(validation)==330
    assert set(model['training_ids'])==development
    assert set(model['training_ids']).isdisjoint(validation)
    variants={}
    for split in ['development','validation']:
        for method,suffix in [('learned','_learned'),('refine','_refine'),('combined','')]:
            rows=read(f'results/{split}_v5{suffix}/predictions.csv')
            assert set(rows)=={k for k,r in truth.items() if r['split']==split}
            for name,r in rows.items():
                a=old[name];gt=truth[name]
                assert r['status']=='ok'
                np.testing.assert_array_equal([float(r['od_x']),float(r['od_y'])],[float(a['od_x']),float(a['od_y'])])
                for key in ['od','fovea']:
                    point=np.array([float(r[key+'_x']),float(r[key+'_y'])])
                    target=np.array([float(gt[key+'_x']),float(gt[key+'_y'])])
                    np.testing.assert_array_equal(target,[float(r['gt_'+key+'_x']),float(r['gt_'+key+'_y'])])
                    assert 0<=point[0]<float(r['width']) and 0<=point[1]<float(r['height'])
                    error=np.linalg.norm(point-target)
                    np.testing.assert_allclose(error,float(r[key+'_error_px']),atol=1e-8)
                    np.testing.assert_allclose(error/float(r['estimated_fov_diameter']),float(r[key+'_error_fov']),atol=1e-12)
                # The image-bound clipping guard introduced after the batch run
                # is inactive on every exported case, so it changes no result.
                coarse=[float(a['fovea_x']),float(a['fovea_y'])];od=[float(a['od_x']),float(a['od_y'])]
                radius=float(a['estimated_fov_diameter'])/2;side=1 if coarse[0]>od[0] else -1
                calibrated,_=calibrate_point(model,coarse,od,radius,side)
                assert 0<=calibrated[0]<float(r['width']) and 0<=calibrated[1]<float(r['height'])
                if method=='learned':np.testing.assert_allclose(calibrated,[float(r['fovea_x']),float(r['fovea_y'])],atol=1e-8)
            variants.setdefault(method,{}).update(rows)
    selected=variants['combined']
    val_rows=[selected[k] for k in sorted(validation)]
    rank=lambda r:float(old[r['image_id']]['fovea_error_px'])-float(r['fovea_error_px'])
    cases={r['image_id'] for r in sorted(val_rows,key=rank)[:4]+sorted(val_rows,key=rank)[-4:]+sorted(val_rows,key=lambda r:-float(r['fovea_error_px']))[:4]}
    names=set(cases)
    names.update(np.random.default_rng(2026).choice(sorted(validation),12,replace=False).tolist())
    names.update(np.random.default_rng(27).choice(sorted(development),4,replace=False).tolist())
    detector=CenterDetector()
    audit=[]
    for i,name in enumerate(sorted(names)):
        a=old[name];b=selected[name]
        result,debug=detector.detect(read_image(Path('data/idrid')/truth[name]['image_path']),return_debug=True)
        np.testing.assert_allclose(result.od_center,[float(a['od_x']),float(a['od_y'])],atol=1e-8,rtol=0)
        np.testing.assert_allclose(debug['position_adjustment']['coarse_point'],[float(a['fovea_x']),float(a['fovea_y'])],atol=1e-8,rtol=0)
        np.testing.assert_allclose(result.fovea_center,[float(b['fovea_x']),float(b['fovea_y'])],atol=1e-8,rtol=0)
        if name in cases:save_debug(Path('results/fovea_cases_v5'),name,debug)
        audit.append(dict(image_id=name,split=truth[name]['split'],full_pipeline_matches_export=True))
        print('Full pipeline audit',i+1,'/',len(names),name,flush=True)
    output=dict(checked_exports=413*3,unique_images=413,unchanged_od=True,
                labels_match_manifest=True,errors_recalculated=True,all_points_in_image=True,
                model_training_count=83,training_validation_overlap=0,
                calibration_clipping_inactive_on_all_exports=True,full_pipeline_audit=audit,
                selection='Fixed random samples plus largest improvements, regressions and remaining errors; no parameter tuning',
                reused_upstream='v3 OD and coarse fovea coordinates reused; full pipeline checked on listed samples')
    Path('results/verification_v5.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    print('Verified',output['checked_exports'],'variant exports;',len(audit),'full-pipeline checks',flush=True)


if __name__=='__main__':main()
