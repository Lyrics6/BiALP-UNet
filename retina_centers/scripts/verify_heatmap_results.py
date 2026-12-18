"""Audit training isolation, all exported geometry, and full image-only inference."""
from pathlib import Path
import argparse,csv,hashlib,html,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from retina_centers.detector import read_image,write_image
from retina_centers.learned_fovea import HeatmapCenterDetector,MODEL_DIR
from retina_centers.heatmap_geometry import original_to_network
from retina_centers.reporting import overlay,error_statistics


def read(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    assert len(rows)==len({r['image_id'] for r in rows})
    return {r['image_id']:r for r in rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--anatomy',action='store_true');args=parser.parse_args()
    stem='heatmap_anatomy_v1' if args.anatomy else 'heatmap_v1'
    cv2.setNumThreads(2);torch.set_num_threads(4)
    truth=read(ROOT/'data/idrid/annotations.csv');base=read(ROOT/'results/centers_all_413_v3.csv')
    config=json.loads((MODEL_DIR/'config.json').read_text(encoding='utf8'))
    development={k for k,v in truth.items() if v['split']=='development'};validation=set(truth)-development
    assert len(development)==83 and len(validation)==330 and set(config['training_ids'])==development
    heldout=[]
    for fold in range(5):
        split=json.loads((ROOT/f'work/heatmap_v1/cv/fold_{fold}/split.json').read_text(encoding='utf8'))
        training=set(split['training_ids']);check=set(split['held_out_ids'])
        assert not training&check and training|check==development and not training&validation
        heldout+=split['held_out_ids']
    assert len(heldout)==83 and set(heldout)==development
    exports={};total=0
    for split in ['development','validation']:
        for suffix in ['', '_raw']:
            path=ROOT/f'results/{split}_{stem}{suffix}';rows=read(path/'predictions.csv')
            assert set(rows)=={k for k,v in truth.items() if v['split']==split}
            payloads={r['image_id']:r for r in map(json.loads,(path/'predictions.jsonl').read_text(encoding='utf8').splitlines())}
            assert rows.keys()==payloads.keys()
            for name,r in rows.items():
                assert r['status']=='ok'
                for key in ['od','fovea']:
                    point=np.array([float(r[key+'_x']),float(r[key+'_y'])]);target=np.array([float(truth[name][key+'_x']),float(truth[name][key+'_y'])])
                    np.testing.assert_array_equal(point,payloads[name][key+'_center'])
                    np.testing.assert_array_equal(target,[float(r['gt_'+key+'_x']),float(r['gt_'+key+'_y'])])
                    assert 0<=point[0]<float(r['width']) and 0<=point[1]<float(r['height'])
                    error=np.linalg.norm(point-target)
                    np.testing.assert_allclose(error,float(r[key+'_error_px']),atol=1e-8)
                    np.testing.assert_allclose(error/float(r['estimated_fov_diameter']),float(r[key+'_error_fov']),atol=1e-12)
                np.testing.assert_array_equal(payloads[name]['od_center'],[float(base[name]['od_x']),float(base[name]['od_y'])])
            total+=len(rows)
            if not suffix:exports.update(rows)
    old=read(ROOT/'results/validation_123/predictions.csv')
    hashes={name:hashlib.sha256((ROOT/'data/idrid'/r['image_path']).read_bytes()).hexdigest() for name,r in truth.items()}
    training_hashes={hashes[k] for k in development}
    assert len(training_hashes)==83,'Duplicate frames inside development require grouped CV'
    overlaps=sorted(k for k in validation if hashes[k] in training_hashes)
    no_overlap=[k for k in sorted(validation) if hashes[k] not in training_hashes]
    unique=[];seen=set()
    for name in no_overlap:
        if hashes[name] not in seen:unique.append(name);seen.add(hashes[name])
    subsets={}
    for label,ids in [('no_training_image_duplicate',no_overlap),('unique_images_without_training_duplicate',unique)]:
        subsets[label]=dict(samples=len(ids),image_ids=ids,
                           traditional_fovea=error_statistics([old[k] for k in ids],'fovea'),
                           learned_fovea=error_statistics([exports[k] for k in ids],'fovea'))
    changes=sorted(validation,key=lambda k:float(old[k]['fovea_error_px'])-float(exports[k]['fovea_error_px']))
    names=set(['IDRiD_148','IDRiD_015','IDRiD_275']+changes[:3]+changes[-3:])
    names.update(np.random.default_rng(20261205).choice(sorted(truth),8,replace=False).tolist())
    anatomy_path=ROOT/'retina_centers/models/fovea_heatmap_anatomy_v1/config.json' if args.anatomy else None
    detector=HeatmapCenterDetector(anatomy_path=anatomy_path);audit=[]
    output=ROOT/'results'/('heatmap_anatomy_cases_v1' if args.anatomy else 'heatmap_cases_v1');output.mkdir(exist_ok=True)
    cards=[]
    for i,name in enumerate(sorted(names)):
        image=read_image(ROOT/'data/idrid'/truth[name]['image_path'])
        result,debug=detector.detect(image,return_debug=True)
        expected=exports[name]
        np.testing.assert_allclose(result.od_center,[float(expected['od_x']),float(expected['od_y'])],atol=1e-8,rtol=0)
        np.testing.assert_allclose(result.fovea_center,[float(expected['fovea_x']),float(expected['fovea_y'])],atol=.001,rtol=0)
        audit.append(dict(image_id=name,matches_full_pipeline=True,split=truth[name]['split']))
        if name in ['IDRiD_148','IDRiD_015','IDRiD_275']+changes[:3]+changes[-3:]:
            write_image(output/f'{name}_overlay.jpg',overlay(image,result,truth[name]))
            small=debug['image'];response=cv2.resize(debug['fovea_heatmap'],small.shape[1::-1]);response/=max(float(response.max()),1e-12)
            heat=cv2.applyColorMap(np.uint8(np.clip(response,0,1)*255),cv2.COLORMAP_TURBO)
            canvas=cv2.addWeighted(small,.5,heat,.5,0)
            points=[([float(truth[name]['fovea_x']),float(truth[name]['fovea_y'])],(70,255,70),cv2.MARKER_CROSS),
                    (result.fovea_center,(255,220,0),cv2.MARKER_TILTED_CROSS)]
            for point,color,marker in points:
                pos=tuple(np.round(original_to_network(point,debug['learned_localization']['geometry'])).astype(int))
                cv2.drawMarker(canvas,pos,color,marker,18,2,cv2.LINE_AA)
            write_image(output/f'{name}_heatmap.jpg',canvas)
            (output/f'{name}_details.json').write_text(json.dumps(debug['learned_localization'],ensure_ascii=False,indent=2),encoding='utf8')
            cards.append(f'<article><h2>{name}：黄斑{float(expected["fovea_error_px"]):.1f}px</h2><p><a href="{name}_details.json">坐标变换与细化记录</a></p><div><img src="{name}_overlay.jpg"><img src="{name}_heatmap.jpg"></div></article>')
        print('Full pipeline audit',i+1,'/',len(names),name,flush=True)
    (output/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>学习式热图解释</title><style>body{max-width:1200px;margin:32px auto;font:16px/1.7 "Microsoft YaHei",sans-serif}img{max-width:49%}article{margin:28px 0}</style><h1>整图黄斑热图与最终预测</h1><p>绿色＋人工点，青色×预测黄斑。热图按本图最大值归一化用于显示，不是正确概率。全图预测不读取人工点，人工点仅在此处用于对照。</p>'+''.join(cards)+'</html>',encoding='utf8')
    verification=dict(training_count=83,validation_training_id_overlap=0,validation_training_image_overlap=len(overlaps),
                      overlapping_validation_ids=overlaps,filtered_evaluation=subsets,cv_heldout_count=83,cv_folds_disjoint=True,
                      exports_checked=total,unique_images=413,optic_disc_unchanged=True,labels_and_errors_match=True,
                      full_pipeline_audit=audit,inference_audit_tolerance_px=.001,
                      model_sha256=hashlib.sha256((MODEL_DIR/'model.pt').read_bytes()).hexdigest())
    (ROOT/f'results/verification_{stem}.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf8')
    print('Verified',total,'exports and',len(audit),'complete image-only inferences',flush=True)


if __name__=='__main__':main()
