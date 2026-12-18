"""Evaluate the development-selected ensemble without changing earlier results."""
from pathlib import Path
import csv,hashlib,html,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from retina_centers.fused_fovea import FusedHeatmapCenterDetector
from retina_centers.detector import DetectionResult,read_image,write_image
from retina_centers.reporting import overlay,write_csv,error_statistics
from retina_centers.__main__ import prediction_row


def read(path):
    return list(csv.DictReader(path.open(encoding='utf-8-sig')))


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4)
    detector=FusedHeatmapCenterDetector();config=detector.config
    annotations=read(ROOT/'data/idrid/annotations.csv')
    assert set(config['training_ids'])=={r['image_id'] for r in annotations if r['split']=='development'}
    base={r['image_id']:r for r in read(ROOT/'results/centers_all_413_v3.csv')}
    traditional={}
    for split in ['development','validation']:
        traditional.update({r['image_id']:r for r in read(ROOT/f'results/{split}_123/predictions.csv')})
    merged=[];merged_payloads=[]
    for split in ['development','validation']:
        output=ROOT/f'results/{split}_heatmap_fusion_v1';output.mkdir(parents=True,exist_ok=True)
        jobs=[r for r in annotations if r['split']==split];rows=[];payloads=[];start=time.perf_counter()
        for i,truth in enumerate(jobs):
            name=truth['image_id'];a=base[name];t=traditional[name]
            image=read_image(ROOT/'data/idrid'/truth['image_path']);radius=float(a['estimated_fov_diameter'])/2
            od=(float(a['od_x']),float(a['od_y']))
            point,detail,_=detector.predict_fovea(image,od_center=od,fov_radius=radius,
                                                traditional_point=(float(t['fovea_x']),float(t['fovea_y'])))
            # Labels are read only after image-only predictions have been produced.
            reasons=[r for r in a['review_reasons'].split(';') if 'optic_disc' in r or 'thick_vessel' in r or r=='low_contrast']
            if detail['member_spread_px']>radius*.05:reasons.append('heatmap_members_disagree')
            result=DetectionResult(od,tuple(point),float(a['estimated_od_radius']),radius*2,
                                   float(a['od_response_score']),detail['heatmap_peak'],reasons,(image.shape[1],image.shape[0]))
            row=prediction_row(name,ROOT/'data/idrid'/truth['image_path'],result)
            row.update(split=split,method_version='heatmap_fusion_v1',fovea_method=config['group'],
                       member_spread_px=detail['member_spread_px'],traditional_weight=detail['traditional_weight'],
                       overlay_path=f'overlays/{name}.jpg')
            for key,pred in [('od',od),('fovea',point)]:
                gt=np.array([float(truth[key+'_x']),float(truth[key+'_y'])]);e=float(np.linalg.norm(gt-pred))
                row.update({f'gt_{key}_x':gt[0],f'gt_{key}_y':gt[1],f'{key}_error_px':e,
                            f'{key}_error_fov':e/(radius*2),f'{key}_error_diagonal':e/np.hypot(*result.image_size)})
            write_image(output/row['overlay_path'],overlay(image,result,truth));rows.append(row)
            payloads.append(dict(image_id=name,split=split,method_version='heatmap_fusion_v1',fusion=detail,**result.to_dict()))
            if (i+1)%25==0:print(split,i+1,'/',len(jobs),'seconds',round(time.perf_counter()-start,1),flush=True)
        write_csv(output/'predictions.csv',rows)
        (output/'predictions.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in payloads),encoding='utf8')
        summary=dict(samples=len(rows),split=split,od=error_statistics(rows,'od'),fovea=error_statistics(rows,'fovea'),
                     elapsed_seconds=time.perf_counter()-start,elapsed_role='Image decoding, neural inference with reused OD, overlay and export; excludes OD detection',
                     frozen_configuration=config,evaluation_role='final_training_fit' if split=='development' else 'same_image_regression_after_review',
                     code_sha256={n:hashlib.sha256((ROOT/'retina_centers'/n).read_bytes()).hexdigest() for n in ['fused_fovea.py','heatmap_fusion.py','heatmap_anatomy.py','heatmap_geometry.py','heatmap_model.py']})
        (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
        cards=''.join(f'<figure><a href="{r["overlay_path"]}"><img loading="lazy" src="{r["overlay_path"]}"></a><figcaption>{html.escape(r["image_id"])}：黄斑误差 {r["fovea_error_px"]:.1f}px</figcaption></figure>' for r in sorted(rows,key=lambda r:-r['fovea_error_px']))
        role='83张开发图的最终拟合输出，不是折外效果' if split=='development' else '330张此前已查看的同图回归，不是独立外部测试'
        page=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>黄斑热图融合结果</title><style>body{{max-width:1200px;margin:32px auto;font:16px/1.7 "Microsoft YaHei",sans-serif}}figure{{display:inline-block;width:47%;margin:1%}}img{{width:100%}}</style><h1>黄斑热图融合结果</h1><p>{role}。绿色＋人工点，黄色×视盘预测，青色×黄斑预测。坐标是原图像素。</p><p><a href="predictions.csv">逐图坐标和误差</a> · <a href="predictions.jsonl">结构化输出</a> · <a href="summary.json">配置与统计</a></p>{cards}</html>'
        (output/'index.html').write_text(page,encoding='utf8')
        merged.extend(rows);merged_payloads.extend(payloads)
        print(split,json.dumps(summary['fovea']),flush=True)
    write_csv(ROOT/'results/centers_all_413_heatmap_fusion_v1.csv',merged)
    (ROOT/'results/centers_all_413_heatmap_fusion_v1.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in merged_payloads),encoding='utf8')


if __name__=='__main__':main()
