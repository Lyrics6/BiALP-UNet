"""Export fixed best-mean recipe errors, separating OOF from final training fit."""
from pathlib import Path
import csv,json,sys,time,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
from retina_centers.stepwise_centers import StepwiseCenterDetector
from retina_centers.detector import read_image,write_image
from retina_centers.reporting import write_csv,error_statistics,overlay
from retina_centers.__main__ import prediction_row

OUTPUT=ROOT/'results/best_centers_snapshot_v1'


def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4);OUTPUT.mkdir(parents=True,exist_ok=True)
    sources=[('330张_最佳均值版_折外误差.csv','stepwise_v1/original330/expanded_predictions.csv','oof330'),
             ('408张_最佳均值版_五折误差.csv','stepwise_v1/expanded/predictions.csv','oof408'),
             ('330张_原默认双模型_对照误差.csv','validation_neural_centers_v1/predictions.csv','default330')]
    metrics={}
    for filename,source,role in sources:
        rows=read(ROOT/'results'/source)
        for r in rows:
            r['evaluation_role']='historical_regression' if role=='default330' else 'outer_fold_held_out'
            if role=='default330':r['overlay_path']='../validation_neural_centers_v1/'+r['overlay_path']
            else:r['overlay_path']='../stepwise_v1/expanded/overlays/'+r.get('canonical_prediction_id',r['image_id'])+'.jpg'
        write_csv(OUTPUT/filename,rows);metrics[role]=dict(samples=len(rows),od=error_statistics(rows,'od'),fovea=error_statistics(rows,'fovea'),file=filename)
    detector=StepwiseCenterDetector();annotations=read(ROOT/'data/idrid/annotations.csv');fitted=[];payloads=[];start=time.perf_counter()
    for i,truth in enumerate(annotations):
        image=read_image(ROOT/'data/idrid'/truth['image_path']);result,debug=detector.detect(image,return_debug=True)
        # Only access manual coordinates after image-only inference.
        row=prediction_row(truth['image_id'],ROOT/'data/idrid'/truth['image_path'],result)
        row.update(method_version='stepwise_v1',recipe=detector.config['selected_recipe'],evaluation_role='final_model_training_fit',
                   original_split=truth['split'],overlay_path=f'final_fit_overlays/{truth["image_id"]}.jpg')
        for key,point in [('od',result.od_center),('fovea',result.fovea_center)]:
            gt=np.array([float(truth[key+'_x']),float(truth[key+'_y'])]);error=float(np.linalg.norm(np.array(point)-gt))
            row.update({'gt_'+key+'_x':gt[0],'gt_'+key+'_y':gt[1],key+'_error_px':error,
                        key+'_error_fov':error/result.fov_diameter,key+'_error_diagonal':error/np.hypot(*result.image_size)})
        write_image(OUTPUT/row['overlay_path'],overlay(image,result,truth));fitted.append(row)
        payloads.append(dict(image_id=truth['image_id'],evaluation_role='final_model_training_fit',localization=debug['localization'],**result.to_dict()))
        if (i+1)%50==0:print('Final fitted export',i+1,'/413 seconds',round(time.perf_counter()-start,1),flush=True)
    filename='413张_最终模型_训练拟合误差.csv';write_csv(OUTPUT/filename,fitted)
    (OUTPUT/'413张_最终模型_预测详情.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in payloads),encoding='utf8')
    metrics['final_fit413']=dict(samples=413,od=error_statistics(fitted,'od'),fovea=error_statistics(fitted,'fovea'),file=filename)
    summary=dict(selection='Best mean fovea OOF recipe from fixed stepwise experiment: expanded RGB',metrics=metrics,
                 warning='OOF and final training-fit are different; no independent external test yet; do not rank methods by training-fit errors',
                 final_model=detector.config,original_default_retained=True)
    (OUTPUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    note='''双中心当前最佳均值版：坐标与误差\n\n选择口径：固定分步实验中，黄斑折外平均误差最低的expanded RGB方案。该方案不包含负收益的血管分支与局部阶段。没有按每张图的人工误差挑选模型。\n\n330张最佳均值版和408张最佳均值版：来自对应图片未参与训练的五折留出模型。330张恢复原编号，同图副本复用同一预测，人工点仍按各编号原值。\n413张最终模型：实际可运行的全408张训练模型，对教师413个文件重新生成的坐标与误差；全部图片内容都参与过该模型训练，属于训练拟合，不能当测试成绩。\n330张原默认双模型：保留作同图回归对照，未替换默认工具。\n\nCSV为UTF-8 BOM，可用Excel打开。od_x/od_y是预测视盘，fovea_x/fovea_y是预测黄斑；gt_开头为人工点；od_error_px/fovea_error_px为原图欧氏像素误差；error_fov为误差除以估计FOV直径。坐标以原图左上角起算。od_radius仅为兼容粗尺度，不是视盘分割。\n\n不同口径分开查看：不能把训练拟合数字与折外数字混合，也不能称为独立外部测试。数据包中的overlay_path为工作目录报告链接，图片不在此数据压缩包内。\n'''
    (OUTPUT/'说明.txt').write_text(note,encoding='utf-8-sig')
    labels={'default330':'原默认330张回归','oof330':'最佳均值版330张折外','oof408':'最佳均值版408张五折','final_fit413':'最终模型413张训练拟合（非测试）'}
    table=[]
    for role in ['default330','oof330','oof408','final_fit413']:
        s=metrics[role];a=s['od'];b=s['fovea']
        table.append(f'<tr><td>{labels[role]}</td><td>{a["mean_px"]:.2f}</td><td>{a["p90_px"]:.2f}</td><td>{b["mean_px"]:.2f}</td><td>{b["p90_px"]:.2f}</td><td>{b["success_at_0.05_fov"]:.2%}</td><td><a href="{s["file"]}">CSV</a></td></tr>')
    cards=''.join(f'<figure><a href="{r["overlay_path"]}"><img loading="lazy" src="{r["overlay_path"]}"></a><figcaption>{r["image_id"]}：视盘{r["od_error_px"]:.1f}px，黄斑{r["fovea_error_px"]:.1f}px；训练拟合</figcaption></figure>' for r in sorted(fitted,key=lambda r:-r['fovea_error_px']))
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>双中心最佳均值版坐标与误差</title><style>body{{max-width:1250px;margin:32px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}figure{{display:inline-block;width:47%;margin:1%;vertical-align:top}}img{{max-width:100%}}</style><h1>双中心最佳均值版：坐标与误差</h1><p>固定选择expanded RGB方案，视盘和黄斑均来自同一版本，没有按人工点逐图挑最好结果。均值最优不代表所有阈值或每张图都最优，原默认双模型继续保留。</p><p><strong>前三行是已有回归/折外评价；最后一行仅为最终模型在训练图上的拟合误差，不是独立测试。</strong>全部413个教师文件都生成了实际最终模型输出，重复图不删除输入，标注保持原值。</p><table><tr><th>数据口径</th><th>视盘均值px</th><th>视盘P90px</th><th>黄斑均值px</th><th>黄斑P90px</th><th>黄斑≤5% FOV</th><th>逐图数据</th></tr>{''.join(table)}</table><p><a href="summary.json">统计和固定模型配置</a> · <a href="说明.txt">字段与评价口径</a> · <a href="../stepwise_v1/index.html">分步贡献对照</a></p><h2>最终模型的413张标记图（训练拟合）</h2><p>绿色＋人工点，黄色×预测视盘，青色×预测黄斑。</p>{cards}</html>'''
    (OUTPUT/'index.html').write_text(page,encoding='utf8')
    package=ROOT/'deliverables/双中心_最佳均值版_坐标与误差_v1.zip';package.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
        for p in list(OUTPUT.glob('*.csv'))+[OUTPUT/'summary.json',OUTPUT/'说明.txt']:z.write(p,p.name)
    print('Generated',OUTPUT,package,flush=True);print(json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
