"""Evaluate the frozen image-trained model with exactly reused v3 OD output."""
from pathlib import Path
import argparse,csv,hashlib,html,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from retina_centers.detector import DetectionResult,read_image,write_image
from retina_centers.learned_fovea import HeatmapCenterDetector,MODEL_DIR
from retina_centers.reporting import overlay,write_csv,error_statistics
from retina_centers.__main__ import prediction_row


def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))


def report(path,rows,split,config,seconds,variant):
    good=[r for r in rows if r['status']=='ok'];path.mkdir(parents=True,exist_ok=True)
    write_csv(path/'predictions.csv',rows)
    is_anatomy='anatomical_prior' in config
    summary=dict(method='ImageNet-pretrained ResNet18 U-Net point heatmaps',method_version='heatmap_anatomy_v1' if is_anatomy else 'heatmap_v1',
                 variant=variant,samples=len(rows),successful=len(good),failed=len(rows)-len(good),split=split,
                 elapsed_seconds=seconds,od=error_statistics(rows,'od'),fovea=error_statistics(rows,'fovea'),
                 model_sha256=config['model_sha256'],training_ids=config['training_ids'],
                 training_count=83,training_split='development',pretraining='ImageNet-1K; no retinal landmark pretrained weights',
                 evaluation_role='training_fit' if split=='development' else 'regression_after_review',
                 estimated_fov_definition='short side of detected retinal bounding box',
                 retained_od='Exactly reused v3 optic disc output; neural OD heatmap is auxiliary only',
                 frozen_configuration=config,
                 code_sha256={name:hashlib.sha256((ROOT/'retina_centers'/name).read_bytes()).hexdigest() for name in ['heatmap_model.py','heatmap_geometry.py','heatmap_anatomy.py','learned_fovea.py']})
    (path/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    stats=[]
    for key,label in [('od','视盘'),('fovea','黄斑')]:
        s=summary[key]
        stats.append(f'<tr><td>{label}</td><td>{s["mean_px"]:.2f}</td><td>{s["median_px"]:.2f}</td><td>{s["p90_px"]:.2f}</td><td>{s["max_px"]:.2f}</td><td>{s["success_at_0.02_fov"]:.1%}</td><td>{s["success_at_0.05_fov"]:.1%}</td></tr>')
    cards=[]
    for r in sorted(good,key=lambda r:-r['fovea_error_px']):
        name=html.escape(r['image_id']);link=r['overlay_path']
        cards.append(f'<figure><a href="{link}"><img loading="lazy" src="{link}"></a><figcaption>{name}：视盘{r["od_error_px"]:.1f}px，黄斑{r["fovea_error_px"]:.1f}px</figcaption></figure>')
    stage='83张开发图的最终拟合输出，不能当作折外成绩' if split=='development' else '330张此前已查看的同图回归比较，不能当作未见独立测试'
    anatomy_note=f'<p>本目录包含宽松视盘—黄斑位置先验，强度{config["anatomical_prior"]["strength"]}。先验仅在83张开发图上拟合与选型，推理使用预测视盘和估计FOV。首次无约束试验的回归尾部观察启发了这一后续方案，整体仍属于迭代回归比较。</p>' if is_anatomy else ''
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>学习式黄斑热图定位</title><style>body{{max-width:1200px;margin:36px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #ddd}}figure{{display:inline-block;width:47%;vertical-align:top;margin:20px 1%}}img{{max-width:100%}}a{{color:#126c91}}</style>
<h1>学习式黄斑热图：{variant}</h1><p>{stage}。视盘输出沿用v3。黄斑网络以ImageNet预训练ResNet18为骨干，输出黄斑与辅助视盘热图，后者不替换正式视盘坐标。</p>
{anatomy_note}
<p>仅83张development人工点进入训练和五折选型。配置冻结后才计算本批结果。外部更大数据集尚未测试。全部坐标和误差均为原图尺度。</p>
<table><tr><th>中心</th><th>均值 px</th><th>中位 px</th><th>P90 px</th><th>最大 px</th><th>≤2% FOV</th><th>≤5% FOV</th></tr>{''.join(stats)}</table>
<p><a href="predictions.csv">逐图坐标与人工误差</a> · <a href="predictions.jsonl">结构化结果</a> · <a href="summary.json">模型来源与固定配置</a></p>
<p>绿色＋人工点，黄色×视盘预测，青色×黄斑预测。热图峰值是空间评分，不是校准的正确概率。2%、5% FOV为项目自定统计阈值。</p><h2>按黄斑误差从大到小排列</h2>{''.join(cards)}</html>'''
    (path/'index.html').write_text(page,encoding='utf8')
    print(split,variant,summary['fovea'],flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--split',choices=['development','validation','all'],default='validation')
    parser.add_argument('--anatomy',action='store_true');args=parser.parse_args()
    cv2.setNumThreads(2);torch.set_num_threads(4)
    anatomy_path=ROOT/'retina_centers/models/fovea_heatmap_anatomy_v1/config.json' if args.anatomy else None
    detector=HeatmapCenterDetector(anatomy_path=anatomy_path);config=detector.config
    annotations=read(ROOT/'data/idrid/annotations.csv')
    assert set(config['training_ids'])=={r['image_id'] for r in annotations if r['split']=='development'}
    base={r['image_id']:r for r in read(ROOT/'results/centers_all_413_v3.csv')}
    splits=['development','validation'] if args.split=='all' else [args.split]
    for split in splits:
        jobs=[r for r in annotations if r['split']==split];start=time.perf_counter()
        stem='heatmap_anatomy_v1' if args.anatomy else 'heatmap_v1'
        outputs={v:ROOT/'results'/(f'{split}_{stem}'+('_raw' if v=='raw' else '')) for v in ['selected','raw']}
        rows={v:[] for v in outputs};payloads={v:[] for v in outputs}
        for output in outputs.values():output.mkdir(parents=True,exist_ok=True)
        for i,truth in enumerate(jobs):
            name=truth['image_id'];a=base[name];image=read_image(ROOT/'data/idrid'/truth['image_path'])
            radius=float(a['estimated_fov_diameter'])/2
            selected,detail,_=detector.predict_fovea(image,fov_radius=radius,od_center=(float(a['od_x']),float(a['od_y'])))
            # Truth is deliberately accessed only after the image-only prediction.
            for variant,point in [('selected',selected),('raw',detail['unconstrained_fovea_center'])]:
                od=(float(a['od_x']),float(a['od_y']))
                reasons=[r for r in a['review_reasons'].split(';') if 'optic_disc' in r or 'thick_vessel' in r or r=='low_contrast']
                if detail['clipped_to_image']:reasons.append('neural_prediction_clipped_to_image')
                result=DetectionResult(od,tuple(point),float(a['estimated_od_radius']),radius*2,
                                       float(a['od_response_score']),detail['heatmap_peak'],reasons,(image.shape[1],image.shape[0]))
                row=prediction_row(name,ROOT/'data/idrid'/truth['image_path'],result)
                row.update(method_version=stem,fovea_method=stem+'_'+variant,
                           heatmap_raw_x=detail['raw_fovea_center'][0],heatmap_raw_y=detail['raw_fovea_center'][1],
                           refinement_applied=detail['refinement_applied'] if variant=='selected' else False,
                           overlay_path=f'overlays/{name}.jpg')
                write_image(outputs[variant]/row['overlay_path'],overlay(image,result,truth))
                for key,pred in [('od',od),('fovea',point)]:
                    gt=np.array([float(truth[key+'_x']),float(truth[key+'_y'])]);e=float(np.linalg.norm(gt-pred))
                    row.update({f'gt_{key}_x':gt[0],f'gt_{key}_y':gt[1],f'{key}_error_px':e,
                                f'{key}_error_fov':e/(radius*2),f'{key}_error_diagonal':e/np.hypot(*result.image_size)})
                rows[variant].append(row);payloads[variant].append(dict(image_id=name,split=split,method_version=stem,
                                                                      variant=variant,learned_localization=detail,**result.to_dict()))
            if (i+1)%25==0:print(split,i+1,'/',len(jobs),'seconds',round(time.perf_counter()-start,1),flush=True)
        for variant,output in outputs.items():
            (output/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in payloads[variant]),encoding='utf8')
            report(output,rows[variant],split,config,time.perf_counter()-start,variant)


if __name__=='__main__':main()
