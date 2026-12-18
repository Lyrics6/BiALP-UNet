"""Audit neural OD, fold calibration, exported points, and default image-only API."""
from pathlib import Path
from unittest.mock import patch
import csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from retina_centers import NeuralCenterDetector,detect_centers
from retina_centers.detector import read_image,write_image
from retina_centers.reporting import write_csv,error_statistics,overlay
from retina_centers.neural_centers import MODEL_DIR


def read(path):
    records=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    assert len(records)==len({r['image_id'] for r in records})
    return {r['image_id']:r for r in records}


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4)
    truth=read(ROOT/'data/idrid/annotations.csv');old=read(ROOT/'results/centers_all_413_v3.csv')
    config=json.loads((MODEL_DIR/'config.json').read_text(encoding='utf8'))
    dev={n for n,r in truth.items() if r['split']=='development'};val=set(truth)-dev
    assert len(dev)==83 and len(val)==330 and set(config['training_ids'])==dev
    oof=json.loads((ROOT/'work/neural_centers_v1/oof.json').read_text(encoding='utf8'));held=[]
    for p in oof['fold_priors']:
        tr=set(p['training_ids']);va=set(p['held_out_ids'])
        assert not tr&va and tr|va==dev and not tr&val and p['prior']['training_count']==len(tr)
        held.extend(va)
        for folder in ['heatmap_v1','heatmap_fusion_v1']:
            split=json.loads((ROOT/f'work/{folder}/cv/fold_{p["fold"]}/split.json').read_text(encoding='utf8'))
            assert tr==set(split['training_ids']) and va==set(split['held_out_ids'])
    assert len(held)==83 and set(held)==dev
    earlier_oof=read(ROOT/'results/od_dependency_diagnostic_v1/aux_od_oof.csv');errors=[]
    for r in oof['records']:
        np.testing.assert_allclose(r['od_center'],[float(earlier_oof[r['image_id']]['aux_od_x']),float(earlier_oof[r['image_id']]['aux_od_y'])],atol=.001,rtol=0)
        gt=[float(truth[r['image_id']]['fovea_'+v]) for v in ['x','y']];selected=r['variants'][str(config['prior_strength'])]
        np.testing.assert_allclose(np.linalg.norm(np.array(selected['point'])-gt),selected['error_px'],atol=1e-8);errors.append(selected['error_px'])
    np.testing.assert_allclose(np.mean(errors),config['selected_oof']['mean_px'],atol=1e-10)
    rows_all={};payloads_all={}
    for split in ['development','validation']:
        directory=ROOT/f'results/{split}_neural_centers_v1';rows=read(directory/'predictions.csv')
        payloads={p['image_id']:p for p in map(json.loads,(directory/'predictions.jsonl').read_text(encoding='utf8').splitlines())}
        assert rows.keys()==payloads.keys() and set(rows)=={n for n,r in truth.items() if r['split']==split}
        summary=json.loads((directory/'summary.json').read_text(encoding='utf8'));assert summary['frozen_configuration']==config
        for name,h in summary['code_sha256'].items():assert hashlib.sha256((ROOT/'retina_centers'/name).read_bytes()).hexdigest()==h
        for name,r in rows.items():
            assert r['status']=='ok' and r['optic_disc_method']=='neural_heatmap'
            np.testing.assert_allclose(float(r['estimated_fov_diameter']),float(old[name]['estimated_fov_diameter']),atol=1e-8)
            np.testing.assert_array_equal(payloads[name]['neural_localization']['prior_od_center'],payloads[name]['od_center'])
            for key in ['od','fovea']:
                point=[float(r[key+'_'+v]) for v in ['x','y']];gt=[float(truth[name][key+'_'+v]) for v in ['x','y']]
                np.testing.assert_array_equal(point,payloads[name][key+'_center']);np.testing.assert_array_equal(gt,[float(r['gt_'+key+'_'+v]) for v in ['x','y']])
                assert np.isfinite(point).all() and 0<=point[0]<float(r['width']) and 0<=point[1]<float(r['height'])
                error=np.linalg.norm(np.array(point)-gt);np.testing.assert_allclose(error,float(r[key+'_error_px']),atol=1e-8)
                np.testing.assert_allclose(error/float(r['estimated_fov_diameter']),float(r[key+'_error_fov']),atol=1e-12)
        rows_all.update(rows);payloads_all.update(payloads)
    diagnostic={p['image_id']:p for p in map(json.loads,(ROOT/'results/od_dependency_diagnostic_v1/predictions.jsonl').read_text(encoding='utf8').splitlines())}
    for name in val:np.testing.assert_allclose(payloads_all[name]['od_center'],diagnostic[name]['auxiliary_od'],atol=.001,rtol=0)
    write_csv(ROOT/'results/centers_all_413_neural_centers_v1.csv',list(rows_all.values()))
    (ROOT/'results/centers_all_413_neural_centers_v1.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in payloads_all.values()),encoding='utf8')
    hashes={n:hashlib.sha256((ROOT/'data/idrid'/r['image_path']).read_bytes()).hexdigest() for n,r in truth.items()};training_hashes={hashes[n] for n in dev}
    assert len(training_hashes)==83
    overlaps=sorted(n for n in val if hashes[n] in training_hashes);no_overlap=sorted(n for n in val if hashes[n] not in training_hashes)
    unique=[];seen=set()
    for n in no_overlap:
        if hashes[n] not in seen:unique.append(n);seen.add(hashes[n])
    previous=read(ROOT/'results/validation_heatmap_fusion_v1/predictions.csv')
    subsets={label:dict(samples=len(ids),image_ids=ids,previous={k:error_statistics([previous[n] for n in ids],k) for k in ['od','fovea']},
                       current={k:error_statistics([rows_all[n] for n in ids],k) for k in ['od','fovea']}) for label,ids in [('no_training_image_duplicate',no_overlap),('unique_without_training_duplicate',unique)]}
    changes=sorted(val,key=lambda n:float(previous[n]['fovea_error_px'])-float(rows_all[n]['fovea_error_px']))
    od_changes=sorted(val,key=lambda n:float(previous[n]['od_error_px'])-float(rows_all[n]['od_error_px']))
    names=set(changes[:3]+changes[-3:]+od_changes[:2]+od_changes[-2:]+['IDRiD_005','IDRiD_015','IDRiD_148','IDRiD_010'])
    names.update(np.random.default_rng(20261206).choice(sorted(truth),6,replace=False).tolist())
    detector=NeuralCenterDetector();audits=[];output=ROOT/'results/neural_centers_cases_v1';output.mkdir(exist_ok=True);cards=[]
    for i,name in enumerate(sorted(names)):
        image=read_image(ROOT/'data/idrid'/truth[name]['image_path'])
        with patch('retina_centers.detector.CenterDetector.detect',side_effect=AssertionError('Traditional OD must not run')):
            result,debug=detector.detect(image,return_debug=True)
        for key in ['od','fovea']:np.testing.assert_allclose(getattr(result,key+'_center'),payloads_all[name][key+'_center'],atol=.001,rtol=0)
        audits.append(dict(image_id=name,full_pipeline_matches=True,traditional_detector_not_called=True))
        write_image(output/f'{name}_overlay.jpg',overlay(image,result,truth[name]));small=debug['image'];images=[]
        for key in ['od_heatmap','fovea_heatmap']:
            heat=cv2.resize(debug[key],small.shape[1::-1]);heat/=max(float(heat.max()),1e-12)
            heat=cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_TURBO);images.append(cv2.addWeighted(small,.5,heat,.5,0))
        write_image(output/f'{name}_heatmaps.jpg',np.hstack(images))
        (output/f'{name}_details.json').write_text(json.dumps(debug['neural_localization'],ensure_ascii=False,indent=2),encoding='utf8')
        cards.append(f'<article><h2>{name}：视盘{float(rows_all[name]["od_error_px"]):.1f}px，黄斑{float(rows_all[name]["fovea_error_px"]):.1f}px</h2><p><a href="{name}_details.json">定位记录</a></p><img src="{name}_overlay.jpg"><img src="{name}_heatmaps.jpg"></article>')
        print('Neural-center full audit',i+1,'/',len(names),name,flush=True)
    result=detect_centers(read_image(ROOT/'data/idrid'/truth['IDRiD_010']['image_path']))
    for key in ['od','fovea']:np.testing.assert_allclose(getattr(result,key+'_center'),payloads_all['IDRiD_010'][key+'_center'],atol=.001,rtol=0)
    (output/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>双中心网络热图核对</title><style>body{max-width:1100px;margin:32px auto;font:16px/1.7 "Microsoft YaHei",sans-serif}img{max-width:100%}</style><h1>双中心网络热图核对</h1><p>每组上方是人工点与预测点，下方左侧为视盘热图，右侧为黄斑热图；按各图最大值归一化显示，不是正确概率。绿色＋人工点，黄色×预测视盘，青色×预测黄斑。</p>'+''.join(cards)+'</html>',encoding='utf8')
    audit=dict(training_count=83,regression_count=330,cv_isolation_passed=True,cv_oof_count=83,exports_checked=413,
               labels_errors_coordinates_match=True,fov_unchanged=True,prior_uses_exported_neural_od=True,neural_od_matches_diagnostic=True,
               public_default_api_neural=True,full_pipeline_audit=audits,overlapping_validation_ids=overlaps,filtered_evaluation=subsets,
               configuration_hash=config['config_sha256_without_self'])
    (ROOT/'results/verification_neural_centers_v1.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print('Verified 413 exports;',len(audits),'full image-only pipelines; public default neural API',flush=True)


if __name__=='__main__':main()
