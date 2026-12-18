"""Batch/annotation CLI for the current two-center neural detector."""
from pathlib import Path
import hashlib,html,json,time
import cv2,numpy as np,torch
from .neural_centers import NeuralCenterDetector,METHOD_VERSION
from .detector import read_image,write_image
from .reporting import overlay,write_csv,error_statistics

ROOT=Path(__file__).resolve().parents[1]
EXTENSIONS={'.jpg','.jpeg','.png','.tif','.tiff','.bmp','.ppm'}


def save_neural_debug(output,name,debug):
    small=debug['image']
    for key in ['od_heatmap','fovea_heatmap']:
        heat=cv2.resize(debug[key],small.shape[1::-1]);heat/=max(float(heat.max()),1e-12)
        colors=cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_TURBO)
        write_image(output/'heatmaps'/f'{name}_{key}.jpg',cv2.addWeighted(small,.5,colors,.5,0))
    (output/'heatmaps'/f'{name}_details.json').write_text(json.dumps(debug['neural_localization'],ensure_ascii=False,indent=2),encoding='utf8')


def write_report(output,rows,split,config,seconds,source=None):
    good=[r for r in rows if r['status']=='ok'];evaluated=source is not None
    info_path=source.parent/'dataset_info.json' if source else None
    info=json.loads(info_path.read_text(encoding='utf8')) if info_path and info_path.exists() else {}
    local=bool(source and source.resolve()==(ROOT/'data/idrid/annotations.csv').resolve())
    summary=dict(method_version=METHOD_VERSION,samples=len(rows),successful=len(good),failed=len(rows)-len(good),split=split,
                 elapsed_seconds=seconds,dataset_info=info,frozen_configuration=config,
                 optic_disc_method='neural_heatmap; no traditional OD prediction or GT point enters inference',
                 estimated_fov_definition='short side of image-only retinal bounding box at max dimension768',
                 od_radius_role=config['od_radius_role'],
                 evaluation_role=({'development':'final_training_fit','all':'mixed_training_and_regression'}.get(split,'same_image_regression_after_review')) if local else ('external_annotated_evaluation' if evaluated else 'image_only_detection'),
                 code_sha256={n:hashlib.sha256((ROOT/'retina_centers'/n).read_bytes()).hexdigest() for n in ['neural_centers.py','fused_fovea.py','heatmap_model.py','heatmap_geometry.py','heatmap_fusion.py','heatmap_anatomy.py']})
    if evaluated:summary.update(od=error_statistics(rows,'od'),fovea=error_statistics(rows,'fovea'))
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    table=''
    if evaluated:
        tr=[]
        for key,label in [('od','视盘'),('fovea','黄斑')]:
            s=summary[key];values=[f'{s[k]:.2f}' if s[k] is not None else '—' for k in ['mean_px','median_px','p90_px','max_px']]
            tr.append('<tr><td>'+label+'</td>'+''.join('<td>'+v+'</td>' for v in values)+f'<td>{s["success_at_0.05_fov"]:.1%}</td></tr>')
        table='<table><tr><th>中心</th><th>均值px</th><th>中位px</th><th>P90px</th><th>最大px</th><th>≤5% FOV</th></tr>'+''.join(tr)+'</table>'
    note=({'development':'83张开发图最终拟合输出，不是折外成绩。','all':'本页混合开发拟合图和此前已查看的回归图，应分别查看development与validation成绩，不能当作未见测试。'}.get(split,'原330张此前已查看，属于同图回归，不是未见独立测试。')) if local else ('本报告对应所指定的外部标注文件。' if evaluated else '单纯图像检测，不读取人工点。')
    cards=[]
    for r in sorted(good,key=lambda r:-r.get('fovea_error_px',0)):
        caption=html.escape(r['image_id'])
        if evaluated:caption+=f'：视盘 {r["od_error_px"]:.1f}px；黄斑 {r["fovea_error_px"]:.1f}px'
        link=r['overlay_path'];cards.append(f'<figure><a href="{link}"><img loading="lazy" src="{link}"></a><figcaption>{caption}</figcaption></figure>')
    failures=''.join('<li>'+html.escape(r['image_id']+': '+r['error'])+'</li>' for r in rows if r['status']!='ok')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>网络视盘与黄斑中心检测</title><style>body{{max-width:1200px;margin:32px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}figure{{display:inline-block;width:47%;margin:1%;vertical-align:top}}img{{max-width:100%}}</style><h1>网络视盘与黄斑中心检测</h1><p>{note}本次共{len(rows)}张，成功{len(good)}张，失败{len(rows)-len(good)}张；失败仍计入成功率分母。</p><p>两个网络各做原图及水平翻转，共四组双中心热图。网络视盘热图直接输出视盘点，并作为黄斑宽松位置约束的参考。人工点仅用于检测后的评价和画图，原图不覆盖。od_radius为FOV粗估的兼容尺度，不是视盘分割边界，也不参与中心定位。</p>{table}<p><a href="predictions.csv">逐图坐标</a> · <a href="predictions.jsonl">结构化输出</a> · <a href="summary.json">统计及模型配置</a></p><p>绿色＋人工点，黄色×预测视盘，青色×预测黄斑。坐标为原图零基(x,y)。评分不是校准的正确概率。5% FOV是本项目自定统计口径。</p><ul>{failures}</ul>{''.join(cards)}</html>'''
    (output/'index.html').write_text(page,encoding='utf8')
    return summary


def run(args):
    from .__main__ import load_annotations,prediction_row
    cv2.setNumThreads(args.threads);torch.set_num_threads(4)
    detector=NeuralCenterDetector(device=getattr(args,'device',None),max_dimension=args.max_dimension)
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    if args.command=='evaluate':
        annotations=load_annotations(args.annotations,args.split)
        jobs=[(r['image_id'],args.annotations.parent/r['image_path'],r) for r in annotations]
    elif args.input.is_dir():
        paths=args.input.rglob('*') if args.recursive else args.input.iterdir()
        paths=sorted(p for p in paths if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.resolve().is_relative_to(output.resolve()))
        jobs=[(p.stem+'_'+hashlib.sha1(str(p.relative_to(args.input)).encode()).hexdigest()[:8],p,None) for p in paths]
    else:jobs=[(args.input.stem,args.input,None)] if args.input.is_file() else []
    if args.limit:jobs=jobs[:args.limit]
    if not jobs:raise ValueError('No input images found')
    rows=[];start=time.perf_counter()
    with (output/'predictions.jsonl').open('w',encoding='utf8') as stream:
        for i,(name,path,truth) in enumerate(jobs):
            try:
                image=read_image(path);result,debug=detector.detect(image,return_debug=True)
                row=prediction_row(name,path,result);row.update(method_version=METHOD_VERSION,optic_disc_method='neural_heatmap',
                       fovea_method='neural_heatmap_with_neural_od_prior',split=getattr(args,'split','unlabeled'),
                       od_member_spread_px=debug['neural_localization']['od_member_spread_px'],
                       fovea_member_spread_px=debug['neural_localization']['fovea_member_spread_px'],overlay_path=f'overlays/{name}.jpg')
                if truth:
                    for key,point in [('od',result.od_center),('fovea',result.fovea_center)]:
                        gt=np.array([float(truth[key+'_x']),float(truth[key+'_y'])])
                        if not (0<=gt[0]<image.shape[1] and 0<=gt[1]<image.shape[0]):raise ValueError('Annotation outside image: '+key)
                        error=float(np.linalg.norm(gt-point))
                        row.update({f'gt_{key}_x':gt[0],f'gt_{key}_y':gt[1],f'{key}_error_px':error,
                                    f'{key}_error_fov':error/result.fov_diameter,f'{key}_error_diagonal':error/np.hypot(*result.image_size)})
                write_image(output/row['overlay_path'],overlay(image,result,truth))
                if args.debug:save_neural_debug(output,name,debug)
                payload=dict(image_id=name,image_path=str(path),status='ok',split=row['split'],method_version=METHOD_VERSION,
                             neural_localization=debug['neural_localization'],**result.to_dict())
            except (ValueError,OSError,cv2.error) as exc:
                row=dict(image_id=name,image_path=str(path),status='failed',method_version=METHOD_VERSION,error=str(exc))
                payload=dict(row);print('FAILED',name,str(exc),flush=True)
            rows.append(row);stream.write(json.dumps(payload,ensure_ascii=False,allow_nan=False)+'\n')
            if (i+1)%25==0 or i+1==len(jobs):print(i+1,'/',len(jobs),'seconds',round(time.perf_counter()-start,1),flush=True)
    write_csv(output/'predictions.csv',rows)
    summary=write_report(output,rows,getattr(args,'split','unlabeled'),detector.config,time.perf_counter()-start,
                         args.annotations if args.command=='evaluate' else None)
    print(json.dumps({k:summary[k] for k in ['samples','successful','failed','od','fovea'] if k in summary},ensure_ascii=False,indent=2))
    return int(summary['failed']>0)
