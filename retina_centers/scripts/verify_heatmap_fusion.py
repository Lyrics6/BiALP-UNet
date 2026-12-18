"""Audit ensemble folds, image hashes, exports, and independent full inference."""
from pathlib import Path
import csv,hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from retina_centers.fused_fovea import FusedHeatmapCenterDetector,MODEL_DIR
from retina_centers.detector import read_image,write_image
from retina_centers.reporting import overlay,error_statistics
from retina_centers.heatmap_geometry import original_to_network


def read(path):
    records=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    assert len(records)==len({r['image_id'] for r in records})
    return {r['image_id']:r for r in records}


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4)
    truth=read(ROOT/'data/idrid/annotations.csv');base=read(ROOT/'results/centers_all_413_v3.csv')
    previous=read(ROOT/'results/validation_heatmap_anatomy_v1/predictions.csv')
    config=json.loads((MODEL_DIR/'config.json').read_text(encoding='utf8'))
    dev={n for n,r in truth.items() if r['split']=='development'};val=set(truth)-dev
    assert len(dev)==83 and len(val)==330 and set(config['training_ids'])==dev
    folds_a=json.loads((ROOT/'work/heatmap_v1/training_config.json').read_text(encoding='utf8'))
    oof=json.loads((ROOT/'work/heatmap_fusion_v1/oof.json').read_text(encoding='utf8'))
    assert len(oof)==83 and {r['image_id'] for r in oof}==dev
    for folder in ['heatmap_v1','heatmap_fusion_v1']:
        held=[]
        for fold in range(5):
            d=json.loads((ROOT/f'work/{folder}/cv/fold_{fold}/split.json').read_text(encoding='utf8'))
            tr=set(d['training_ids']);va=set(d['held_out_ids'])
            assert not tr&va and tr|va==dev and not tr&val
            expected={n for n,f in zip(folds_a['training_ids'],folds_a['fold_ids']) if f==fold}
            assert va==expected
            held.extend(va)
        assert len(held)==83 and set(held)==dev
    for r in oof:
        expected=folds_a['fold_ids'][folds_a['training_ids'].index(r['image_id'])]
        assert r['fold']==expected
        p=r['recipes'][config['point_recipe']['name']]['point']
        gt=[float(truth[r['image_id']][f'fovea_{v}']) for v in ['x','y']]
        np.testing.assert_allclose(np.linalg.norm(np.array(p)-gt),r['recipes'][config['point_recipe']['name']]['error_px'],atol=1e-8)
    all_rows={};all_payloads={}
    for split in ['development','validation']:
        output=ROOT/f'results/{split}_heatmap_fusion_v1';rows=read(output/'predictions.csv')
        summary=json.loads((output/'summary.json').read_text(encoding='utf8'))
        assert summary['frozen_configuration']==config
        for name,expected in summary['code_sha256'].items():
            assert hashlib.sha256((ROOT/'retina_centers'/name).read_bytes()).hexdigest()==expected,('Export/source version mismatch',split,name)
        payloads={r['image_id']:r for r in map(json.loads,(output/'predictions.jsonl').read_text(encoding='utf8').splitlines())}
        assert rows.keys()==payloads.keys() and set(rows)=={n for n,r in truth.items() if r['split']==split}
        for name,r in rows.items():
            assert r['status']=='ok' and payloads[name]['split']==split
            for key in ['od','fovea']:
                point=np.array([float(r[key+'_x']),float(r[key+'_y'])]);gt=[float(truth[name][key+'_'+v]) for v in ['x','y']]
                np.testing.assert_array_equal(point,payloads[name][key+'_center'])
                np.testing.assert_array_equal(gt,[float(r['gt_'+key+'_'+v]) for v in ['x','y']])
                assert np.isfinite(point).all() and 0<=point[0]<float(r['width']) and 0<=point[1]<float(r['height'])
                error=np.linalg.norm(point-gt)
                np.testing.assert_allclose(error,float(r[key+'_error_px']),atol=1e-8)
                np.testing.assert_allclose(error/float(r['estimated_fov_diameter']),float(r[key+'_error_fov']),atol=1e-12)
            np.testing.assert_array_equal(payloads[name]['od_center'],[float(base[name]['od_x']),float(base[name]['od_y'])])
        all_rows.update(rows);all_payloads.update(payloads)
    merged=read(ROOT/'results/centers_all_413_heatmap_fusion_v1.csv')
    merged_payloads={r['image_id']:r for r in map(json.loads,(ROOT/'results/centers_all_413_heatmap_fusion_v1.jsonl').read_text(encoding='utf8').splitlines())}
    assert merged==all_rows and merged_payloads==all_payloads
    hashes={n:hashlib.sha256((ROOT/'data/idrid'/r['image_path']).read_bytes()).hexdigest() for n,r in truth.items()}
    dev_hashes={hashes[n] for n in dev};assert len(dev_hashes)==83
    overlaps=sorted(n for n in val if hashes[n] in dev_hashes)
    no_overlap=[n for n in sorted(val) if hashes[n] not in dev_hashes];unique=[];seen=set()
    for n in no_overlap:
        if hashes[n] not in seen:unique.append(n);seen.add(hashes[n])
    subsets={}
    for label,ids in [('no_training_image_duplicate',no_overlap),('unique_images_without_training_duplicate',unique)]:
        subsets[label]=dict(samples=len(ids),image_ids=ids,previous=error_statistics([previous[n] for n in ids],'fovea'),
                           fusion=error_statistics([all_rows[n] for n in ids],'fovea'))
    changes=sorted(val,key=lambda n:float(previous[n]['fovea_error_px'])-float(all_rows[n]['fovea_error_px']))
    cases=set(['IDRiD_005','IDRiD_015','IDRiD_148']+changes[:3]+changes[-3:])
    names=cases|set(np.random.default_rng(20261205).choice(sorted(truth),8,replace=False).tolist())
    detector=FusedHeatmapCenterDetector();audits=[];output=ROOT/'results/heatmap_fusion_cases_v1';output.mkdir(exist_ok=True)
    cards=[]
    for i,name in enumerate(sorted(names)):
        image=read_image(ROOT/'data/idrid'/truth[name]['image_path']);start=time.perf_counter()
        result,debug=detector.detect(image,return_debug=True);seconds=time.perf_counter()-start;r=all_rows[name]
        np.testing.assert_allclose(result.od_center,[float(r['od_x']),float(r['od_y'])],atol=1e-8,rtol=0)
        np.testing.assert_allclose(result.fovea_center,[float(r['fovea_x']),float(r['fovea_y'])],atol=.001,rtol=0)
        np.testing.assert_allclose(debug['fusion']['member_points'],all_payloads[name]['fusion']['member_points'],atol=.001,rtol=0)
        audits.append(dict(image_id=name,split=truth[name]['split'],matches_full_pipeline=True,seconds=seconds))
        if name in cases:
            write_image(output/f'{name}_overlay.jpg',overlay(image,result,truth[name]))
            small=debug['image'];response=cv2.resize(debug['heatmap'],small.shape[1::-1]);response/=max(float(response.max()),1e-12)
            heat=cv2.applyColorMap(np.uint8(np.clip(response,0,1)*255),cv2.COLORMAP_TURBO);canvas=cv2.addWeighted(small,.5,heat,.5,0)
            gt=[float(truth[name]['fovea_'+v]) for v in ['x','y']]
            for point,color,marker in [(gt,(70,255,70),cv2.MARKER_CROSS),(result.fovea_center,(255,220,0),cv2.MARKER_TILTED_CROSS)]:
                pos=tuple(np.round(original_to_network(point,debug['fusion']['geometry'])).astype(int))
                cv2.drawMarker(canvas,pos,color,marker,18,2,cv2.LINE_AA)
            write_image(output/f'{name}_heatmap.jpg',canvas)
            (output/f'{name}_details.json').write_text(json.dumps(debug['fusion'],ensure_ascii=False,indent=2),encoding='utf8')
            cards.append(f'<article><h2>{name}：{float(r["fovea_error_px"]):.1f}px</h2><p><a href="{name}_details.json">各成员坐标与分歧</a></p><img src="{name}_overlay.jpg"><img src="{name}_heatmap.jpg"></article>')
        print('Full fusion pipeline audit',i+1,'/',len(names),name,flush=True)
    (output/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>融合黄斑热图解释</title><style>body{max-width:1200px;margin:32px auto;font:16px/1.7 "Microsoft YaHei",sans-serif}img{max-width:49%}</style><h1>融合黄斑热图解释</h1><p>绿色＋人工点，青色×预测。热图按本图最大值归一化，仅供显示，不是正确概率。人工点仅用于预测后的评价。</p>'+''.join(cards)+'</html>',encoding='utf8')
    audit=dict(training_count=83,validation_count=330,cv_both_models_same_disjoint_folds=True,cv_oof_checked=83,
               overlapping_validation_ids=overlaps,filtered_evaluation=subsets,exports_checked=413,
               optic_disc_unchanged=True,labels_and_errors_match=True,merged_exports_match=True,
               full_pipeline_audit=audits,inference_tolerance_px=.001,configuration_hash=config['config_sha256_without_self'])
    (ROOT/'results/verification_heatmap_fusion_v1.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print('Verified all 413 exports and',len(audits),'full image-only inferences',flush=True)


if __name__=='__main__':main()
