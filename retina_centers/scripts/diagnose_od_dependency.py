"""Diagnostic only: isolate OD-location effects on the frozen fovea ensemble.

Oracle variants deliberately use manual OD points after image-only inference.
They are counterfactual diagnostics, never a deployable or selected method.
"""
from pathlib import Path
import csv,hashlib,html,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from retina_centers.fused_fovea import FusedHeatmapCenterDetector
from retina_centers.detector import read_image,write_image
from retina_centers.heatmap_geometry import letterbox
from retina_centers.heatmap_model import probability_maps
from retina_centers.heatmap_fusion import align_heatmap,heatmap_point
from retina_centers.heatmap_anatomy import fit_anatomy,regularize_heatmap
from retina_centers.reporting import write_csv,error_statistics

OUTPUT=ROOT/'results/od_dependency_diagnostic_v1'
LABELS={'current':'当前预测视盘＋现有先验','no_prior':'不使用位置先验',
        'oracle_same_prior':'人工视盘＋现有先验（诊断）',
        'oracle_refit_prior':'人工视盘＋开发集人工视盘重新拟合先验（诊断）',
        'aux_od_same_prior':'网络辅助视盘＋现有先验（诊断）'}


def read(path):
    rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
    assert len(rows)==len({r['image_id'] for r in rows})
    return {r['image_id']:r for r in rows}


@torch.inference_mode()
def raw_maps(detector,image):
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);views={}
    for size in {512}|{m[1] for m in detector.config['members']}:
        views[size]=letterbox(rgb,size)
    geo=views[512][1];maps=[]
    for name,size,flip in detector.config['members']:
        box,g=views[size]
        batch=torch.from_numpy(box.transpose(2,0,1).copy()).unsqueeze(0).to(detector.device).float()/255
        with torch.autocast(detector.device.type,enabled=detector.device.type=='cuda'):
            value=probability_maps(detector.models[name],batch.flip(-1) if flip else batch)[0]
        if flip:value=value.flip(-1)
        value=value.cpu().numpy()
        maps.append(np.stack([align_heatmap(channel,g,geo) for channel in value]))
    return np.mean(maps,axis=0),geo


def stats(records,key):
    rows=[dict(status='ok',fovea_error_px=r[key+'_error_px'],fovea_error_fov=r[key+'_error_fov'],
               fovea_error_diagonal=r[key+'_error_diagonal']) for r in records]
    return error_statistics(rows,'fovea')


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4);OUTPUT.mkdir(parents=True,exist_ok=True)
    annotations=read(ROOT/'data/idrid/annotations.csv');base=read(ROOT/'results/centers_all_413_v3.csv')
    exported=read(ROOT/'results/validation_heatmap_fusion_v1/predictions.csv')
    detector=FusedHeatmapCenterDetector();config=detector.config
    assert config['point_recipe']['kind']=='neural','This diagnostic isolates neural heatmap priors only'
    development=[r for r in annotations.values() if r['split']=='development']
    assert {r['image_id'] for r in development}==set(config['training_ids'])
    # This alternative prior uses only development labels, never regression labels.
    offsets=[]
    for row in development:
        name=row['image_id'];od=np.array([float(row['od_x']),float(row['od_y'])])
        fovea=np.array([float(row['fovea_x']),float(row['fovea_y'])]);radius=float(base[name]['estimated_fov_diameter'])/2
        side=1 if od[0]<float(base[name]['width'])/2 else -1
        offsets.append((fovea-od)*[side,1]/radius)
    oracle_prior=fit_anatomy(offsets);records=[];payloads=[];start=time.perf_counter();panels={}
    for i,(name,row) in enumerate((n,r) for n,r in annotations.items() if r['split']=='validation'):
        image=read_image(ROOT/'data/idrid'/row['image_path']);maps,geo=raw_maps(detector,image)
        a=base[name];od=np.array([float(a['od_x']),float(a['od_y'])]);radius=float(a['estimated_fov_diameter'])/2
        # Network inference above takes only the original image. Labels below are diagnostic interventions.
        gt_od=np.array([float(row['od_x']),float(row['od_y'])]);gt=np.array([float(row['fovea_x']),float(row['fovea_y'])])
        aux_od=heatmap_point(maps[1],geo)
        def constrained(point,prior):
            return heatmap_point(regularize_heatmap(maps[0],geo,point,radius,prior,config['prior_strength']),geo)
        points=dict(current=constrained(od,config['prior']),no_prior=heatmap_point(maps[0],geo),
                    oracle_same_prior=constrained(gt_od,config['prior']),oracle_refit_prior=constrained(gt_od,oracle_prior),
                    aux_od_same_prior=constrained(aux_od,config['prior']))
        np.testing.assert_allclose(points['current'],[float(exported[name]['fovea_x']),float(exported[name]['fovea_y'])],rtol=0,atol=.001)
        record=dict(image_id=name,od_error_px=float(np.linalg.norm(od-gt_od)),aux_od_error_px=float(np.linalg.norm(aux_od-gt_od)),
                    od_error_fov=float(np.linalg.norm(od-gt_od))/(radius*2),aux_od_error_fov=float(np.linalg.norm(aux_od-gt_od))/(radius*2),
                    od_error_diagonal=float(np.linalg.norm(od-gt_od))/np.hypot(*geo['original_size']),
                    aux_od_error_diagonal=float(np.linalg.norm(aux_od-gt_od))/np.hypot(*geo['original_size']),
                    od_side_wrong=bool((od[0]<image.shape[1]/2)!=(gt_od[0]<image.shape[1]/2)))
        for key,point in points.items():
            error=float(np.linalg.norm(point-gt))
            record.update({key+'_x':float(point[0]),key+'_y':float(point[1]),key+'_error_px':error,
                           key+'_error_fov':error/(radius*2),key+'_error_diagonal':error/np.hypot(*geo['original_size'])})
        changes=[]
        for dx,dy in [(50,0),(-50,0),(0,50),(0,-50)]:
            point=constrained(od+[dx,dy],config['prior']);changes.append(float(np.linalg.norm(point-points['current'])))
        record.update(od_shift_50_mean_fovea_movement_px=float(np.mean(changes)),od_shift_50_max_fovea_movement_px=max(changes),
                      oracle_fovea_movement_px=float(np.linalg.norm(points['oracle_same_prior']-points['current'])),
                      oracle_error_reduction_px=float(np.linalg.norm(points['current']-gt)-np.linalg.norm(points['oracle_same_prior']-gt)))
        records.append(record)
        payloads.append(dict(image_id=name,predicted_od=od.tolist(),manual_od=gt_od.tolist(),auxiliary_od=aux_od.tolist(),manual_fovea=gt.tolist(),
                             fovea_points={k:p.tolist() for k,p in points.items()},od_shift_50_movements_px=changes,
                             purpose='Diagnostic only; oracle variants require manual OD and are not deployable'))
        # Keep a small thumbnail for every image so later case choice cannot require reinference.
        small,_=letterbox(image,768);panels[name]=small
        if (i+1)%25==0:print('OD dependency diagnostic',i+1,'/330 seconds',round(time.perf_counter()-start,1),flush=True)
    write_csv(OUTPUT/'predictions.csv',records)
    (OUTPUT/'predictions.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in payloads),encoding='utf8')
    metrics={key:stats(records,key) for key in LABELS};od_metrics={key:stats(records,key) for key in ['od','aux_od']}
    hashes={n:hashlib.sha256((ROOT/'data/idrid'/r['image_path']).read_bytes()).hexdigest() for n,r in annotations.items()}
    dev_hashes={hashes[r['image_id']] for r in development};seen=set();unique=[]
    for record in records:
        h=hashes[record['image_id']]
        if h not in dev_hashes and h not in seen:unique.append(record);seen.add(h)
    reductions=np.array([r['oracle_error_reduction_px'] for r in records]);movements=np.array([r['oracle_fovea_movement_px'] for r in records])
    shifts=np.array([r['od_shift_50_max_fovea_movement_px'] for r in records])
    sensitivity=dict(oracle_same_prior_improved_over10=int((reductions>10).sum()),oracle_same_prior_worsened_over10=int((reductions<-10).sum()),
                     oracle_same_prior_movement_over10=int((movements>10).sum()),oracle_same_prior_mean_movement=float(movements.mean()),
                     shift_50_max_movement_mean=float(shifts.mean()),shift_50_max_movement_p90=float(np.percentile(shifts,90)),
                     shift_50_max_movement_max=float(shifts.max()),shift_50_images_moving_over10=int((shifts>10).sum()),
                     od_side_wrong=sum(r['od_side_wrong'] for r in records))
    summary=dict(samples=330,metrics=metrics,od_metrics=od_metrics,sensitivity=sensitivity,unique_nontraining_images=len(unique),
                 unique_nontraining_metrics={key:stats(unique,key) for key in LABELS},frozen_configuration_hash=config['config_sha256_without_self'],
                 oracle_refit_prior=oracle_prior,prior_fit_ids=[r['image_id'] for r in development],
                 diagnostic_only=True,production_modified=False,evaluation_role='previously_reviewed_same_image_regression',
                 cautions=['Oracle uses manual OD; cannot be deployed','Changing OD without refitting prior also changes calibration',
                           'Oracle is not a guaranteed error lower bound','Auxiliary OD head is not selected or validated for production'],
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUTPUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    colors={'current':'#148d77','no_prior':'#ba7836','oracle_same_prior':'#608ab3','oracle_refit_prior':'#805aa9'}
    for key,label in [('current','Predicted OD'),('no_prior','No anatomy prior'),('oracle_same_prior','Manual OD / same prior'),('oracle_refit_prior','Manual OD / refitted prior')]:
        errors=np.sort([r[key+'_error_px'] for r in records]);axes[0].plot(errors,np.arange(1,331)/330*100,label=label,color=colors[key])
    axes[0].set(xlim=(0,220),ylim=(0,100),xlabel='Fovea error (original px)',ylabel='Images within threshold (%)');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    axes[1].scatter([r['od_error_px'] for r in records],reductions,s=14,alpha=.6,color='#148d77');axes[1].axhline(0,ls='--',lw=1,color='#888')
    axes[1].set(xlabel='Current OD error (original px)',ylabel='Fovea error reduction with manual OD (px)');axes[1].grid(alpha=.2)
    fig.suptitle('Frozen model diagnosis, N=330; manual OD variants are not deployable');fig.tight_layout();fig.savefig(OUTPUT/'diagnostic.png',dpi=160);plt.close(fig)
    by_id={r['image_id']:r for r in records};payload_by_id={r['image_id']:r for r in payloads}
    cases=list(dict.fromkeys([r['image_id'] for r in sorted(records,key=lambda r:-r['oracle_error_reduction_px'])[:4]]+
                            [r['image_id'] for r in sorted(records,key=lambda r:r['oracle_error_reduction_px'])[:3]]+['IDRiD_015','IDRiD_089','IDRiD_005']))
    cards=[]
    for name in cases:
        canvas=panels[name].copy();geo=letterbox(np.empty((int(base[name]['height']),int(base[name]['width']),3),np.uint8),768)[1]
        from retina_centers.heatmap_geometry import original_to_network
        p=payload_by_id[name]
        for point,color,marker in [(p['manual_fovea'],(70,255,70),cv2.MARKER_CROSS),
                                   (p['fovea_points']['current'],(255,220,0),cv2.MARKER_TILTED_CROSS),
                                   (p['fovea_points']['oracle_same_prior'],(220,60,250),cv2.MARKER_DIAMOND),
                                   (p['predicted_od'],(0,220,255),cv2.MARKER_TILTED_CROSS),(p['manual_od'],(70,255,70),cv2.MARKER_CROSS)]:
            pos=tuple(np.round(original_to_network(point,geo)).astype(int));cv2.drawMarker(canvas,pos,color,marker,17,2,cv2.LINE_AA)
        write_image(OUTPUT/f'{name}.jpg',canvas);r=by_id[name]
        cards.append(f'<figure><a href="{name}.jpg"><img loading="lazy" src="{name}.jpg"></a><figcaption>{name}：视盘误差{r["od_error_px"]:.1f}px；黄斑误差{r["current_error_px"]:.1f}→{r["oracle_same_prior_error_px"]:.1f}px（换人工视盘、同先验）</figcaption></figure>')
    table=''.join(f'<tr><td>{html.escape(LABELS[k])}</td><td>{s["mean_px"]:.2f}</td><td>{s["median_px"]:.2f}</td><td>{s["p90_px"]:.2f}</td><td>{s["max_px"]:.2f}</td><td>{s["success_at_0.05_fov"]:.1%}</td></tr>' for k,s in metrics.items())
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>视盘误差对黄斑的影响诊断</title><style>body{{max-width:1200px;margin:32px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:10px;border-bottom:1px solid #ddd}}img{{max-width:100%}}figure{{display:inline-block;width:47%;margin:1%;vertical-align:top}}a{{color:#126c91}}</style>
<h1>视盘误差对黄斑的影响诊断</h1><p>当前双模型黄斑网络先从整图生成热图，不以传统视盘点为网络输入。后处理将视盘—黄斑位置先验乘入热图，此时依赖传统视盘预测与估计FOV。正式视盘仍是此前的亮度、类圆形和粗血管汇聚候选评分，辅助神经网络视盘头没有替换它。</p>
<p>固定同一组模型、原图、FOV和未约束热图，只改变后处理的视盘来源或移除先验。当前分支330张坐标已逐图与正式导出核对，容差0.001px。以下人工视盘分支是反事实诊断，实际推理拿不到这些点，不能当成新方法的可交付成绩，也不是必然更好的误差下界。</p>
<table><tr><th>黄斑后处理</th><th>均值px</th><th>中位px</th><th>P90px</th><th>最大px</th><th>≤5% FOV</th></tr>{table}</table>
<p>传统视盘均值{od_metrics['od']['mean_px']:.2f}px，P90 {od_metrics['od']['p90_px']:.2f}px，最大{od_metrics['od']['max_px']:.2f}px；辅助网络视盘均值{od_metrics['aux_od']['mean_px']:.2f}px。视盘误差与黄斑误差不是一比一叠加关系。固定宽松先验下，换人工视盘后{ sensitivity['oracle_same_prior_improved_over10']}张黄斑误差改善超过10px，{sensitivity['oracle_same_prior_worsened_over10']}张退化超过10px；没有错误左右侧判断的图像数为{330-sensitivity['od_side_wrong']}。</p>
<p>敏感性试验：每张图分别将预测视盘向上、下、左、右移动50px，保留最大发生的黄斑坐标移动量。这一最大移动量的均值{sensitivity['shift_50_max_movement_mean']:.2f}px，P90 {sensitivity['shift_50_max_movement_p90']:.2f}px，最大{sensitivity['shift_50_max_movement_max']:.2f}px；{sensitivity['shift_50_images_moving_over10']}张超过10px。该试验测的是坐标敏感性，不是新的定位误差成绩。</p>
<p>“人工视盘＋现有先验”用于隔离坐标替换影响；现有先验原本围绕预测视盘拟合，直接换点可能不完全匹配，因此另列只用83张开发图人工视盘重新拟合先验的分支。辅助网络视盘分支是诊断对照，没有经过开发折外选型，不自动采用。当前330张曾被多轮查看，属于同图回归；去除训练重叠及内部重复后的325张统计在JSON中。未修改生产模型、配置、入口或正式结果。</p>
<p><a href="predictions.csv">逐图误差和敏感性</a> · <a href="predictions.jsonl">各分支坐标</a> · <a href="summary.json">完整统计与诊断配置</a></p><img src="diagnostic.png" alt="视盘来源对黄斑误差的影响"><h2>影响较大与残余失败案例</h2><p>绿色＋人工点（视盘和黄斑），黄色×预测视盘，青色×当前黄斑，紫色菱形为换人工视盘后的诊断黄斑。重合符号可能互相覆盖。</p>{''.join(cards)}</html>'''
    (OUTPUT/'index.html').write_text(page,encoding='utf8')
    print(json.dumps(dict(metrics=metrics,od_metrics=od_metrics,sensitivity=sensitivity),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
