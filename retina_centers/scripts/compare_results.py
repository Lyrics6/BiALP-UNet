"""Compare image-matched versions, including improvements and regressions."""
import argparse
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with (path/'predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len({r['image_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate image identifiers')
    return {r['image_id']:r for r in rows}


def compare(before, after, output, case_ids=None):
    old, new = read(before), read(after)
    if old.keys() != new.keys():
        raise ValueError('Versions must contain the same image identifiers')
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in sorted(old):
        a, b = old[name], new[name]
        row = dict(image_id=name, old_status=a['status'], new_status=b['status'])
        for key in ['od','fovea']:
            for version, source in [('old',a),('new',b)]:
                row[f'{version}_{key}_error_px'] = float(source[f'{key}_error_px']) if source['status']=='ok' else None
            row[f'{key}_improvement_px'] = (row[f'old_{key}_error_px']-row[f'new_{key}_error_px']
                                           if row[f'old_{key}_error_px'] is not None and row[f'new_{key}_error_px'] is not None else None)
        rows.append(row)
    with (output/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]));writer.writeheader();writer.writerows(rows)
    old_summary=json.loads((before/'summary.json').read_text(encoding='utf8'))
    new_summary=json.loads((after/'summary.json').read_text(encoding='utf8'))
    is_v3 = new_summary.get('method_version') == 'v3'
    is_v4 = new_summary.get('fovea_method') == 'arcade' or new_summary.get('method_version') == 'v4'
    is_triple = new_summary.get('fovea_method')=='triple'
    is_v5 = new_summary.get('method_version') == 'v5' and new_summary.get('fovea_method') in {'learned','refine','combined','triple'}
    title = '黄斑位置校正与原图精定位对比' if is_v5 else ('黄斑血管弓方向实验对比' if is_v4 else ('粗血管汇聚证据改进对比' if is_v3 else '亮斑干扰改进对比'))
    changes = ('改动：双侧亮度检查提取多尺度粗血管，排除单侧亮斑边缘；综合径向一致性、方向多样性、角度覆盖和支撑量；在视盘邻域聚合证据。保留类圆/椭圆筛选，并修正细化中心的搜索边界评分。'
               if is_v3 else '改动：多候选视盘筛选；类圆/椭圆形状与尺度约束；血管方向汇聚和环周边缘证据；局部一致时融合中心；黄斑附近亮区干扰较强时，抑制辅助图亮区并提高位置约束。')
    if is_v4:
        changes='试验：识别上下血管弓，以视盘附近血管起点约束中轴；仅在上下支均有覆盖、拟合稳定时，保守旋转黄斑预期点、位置评分和搜索区域。修正幅度为拟合角度×拟合质量×0.35；证据不足时沿用 v3。视盘检测算法沿用 v3。'
    if is_v5:
        changes='改动：用 83 张开发图学习候选黄斑相对视盘的位置校正，移动幅度设上限；随后在原图局部裁剪中，用多个尺度的暗区与形状证据细化中心，证据不足时保留输入点。方案由开发集五折折外比较选定，再冻结到本批回归图。视盘检测沿用 v3。'
    if is_triple:
        title='黄斑三项组合与2＋3对比'
        changes='三项组合先使用上下血管弓方向修正粗定位，再做相对位置校正及原图局部精定位。直接串联与重新拟合校正在 83 张开发图上做五折折外比较，选用直接串联后冻结参数，未用这 330 张的人工点选择组合。原默认2＋3保持不变。'
    od_identical=all(a['status']=='ok' and new[name]['status']=='ok'
                     and abs(float(a['od_x'])-float(new[name]['od_x']))<1e-9
                     and abs(float(a['od_y'])-float(new[name]['od_y']))<1e-9 for name,a in old.items())
    if (is_v4 or is_v5) and not od_identical:raise ValueError('The fovea-only experiment unexpectedly changed OD coordinates')
    summary={'samples':len(rows),'before':old_summary,'after':new_summary,
             'optic_disc_coordinates_identical':od_identical,
             'note':'The same previously reviewed local images are compared. This is a regression comparison, not an independent unseen test.'}
    for key in ['od','fovea']:
        diff=[r[f'{key}_improvement_px'] for r in rows if r[f'{key}_improvement_px'] is not None]
        summary[key+'_changed']={'improved_by_more_than_10px':sum(v>10 for v in diff),
                                 'worsened_by_more_than_10px':sum(v < -10 for v in diff)}
    (output/'comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,key,plot_title in zip(axes,['od','fovea'],['Optic disc','Fovea']):
        valid=[r for r in rows if r[f'{key}_improvement_px'] is not None]
        a=np.array([r[f'old_{key}_error_px'] for r in valid]);b=np.array([r[f'new_{key}_error_px'] for r in valid])
        ax.scatter(a,b,s=14,alpha=.55,color='#168caa')
        limit=max(float(a.max()),float(b.max()))*1.05
        ax.plot([1,limit],[1,limit],color='#888',ls='--',lw=1)
        ax.set(xscale='log',yscale='log',xlim=(1,limit),ylim=(1,limit),xlabel='Before error (original px)',ylabel='After error (original px)',title=plot_title)
        ax.grid(alpha=.2)
    fig.suptitle(f'Same-image regression comparison / N={len(rows)} / below diagonal = improved')
    fig.tight_layout();fig.savefig(output/'error_comparison.png',dpi=160);plt.close(fig)
    metrics=[]
    for key,label in [('od','视盘'),('fovea','黄斑')]:
        a,b=old_summary[key],new_summary[key]
        metrics.append(f'<tr><td>{label}</td><td>{a["mean_px"]:.2f} → {b["mean_px"]:.2f}</td><td>{a["median_px"]:.2f} → {b["median_px"]:.2f}</td><td>{a["p90_px"]:.2f} → {b["p90_px"]:.2f}</td><td>{a["success_at_0.02_fov"]:.1%} → {b["success_at_0.02_fov"]:.1%}</td><td>{a["success_at_0.05_fov"]:.1%} → {b["success_at_0.05_fov"]:.1%}</td></tr>')
    def gallery(selected):
        cards=[]
        for row in selected:
            name=row['image_id'];a,b=old[name],new[name]
            # before/after are both subfolders of the common results directory.
            old_link='../'+before.name+'/'+a.get('overlay_path','')
            new_link='../'+after.name+'/'+b.get('overlay_path','')
            if a['status']!='ok' or b['status']!='ok':continue
            debug_path=after.parent/'vessel_cases_v3'/'heatmaps'/f'{name}_thick_vessel_response.jpg'
            extra=(f'<p><a href="../vessel_cases_v3/heatmaps/{name}_thick_vessel_response.jpg">粗血管响应</a> · <a href="../vessel_cases_v3/heatmaps/{name}_thick_vessel_directions.jpg">血管方向</a> · <a href="../vessel_cases_v3/heatmaps/{name}_od_candidates.jpg">候选汇聚评分</a></p>' if is_v3 and debug_path.is_file() else '')
            if is_v4 and (after.parent/'arcade_cases_v4'/'heatmaps'/f'{name}_arcades.jpg').is_file():
                extra=f'<p><a href="../arcade_cases_v4/heatmaps/{name}_arcades.jpg">血管弓与方向拟合</a> · <a href="../arcade_cases_v4/heatmaps/{name}_arcade_fit.json">拟合数值</a></p>'
            if is_v5 and not is_triple and (after.parent/'fovea_cases_v5'/'heatmaps'/f'{name}_fine_crop.jpg').is_file():
                extra=f'<p><a href="../fovea_cases_v5/heatmaps/{name}_fine_crop.jpg">原图局部精定位</a> · <a href="../fovea_cases_v5/heatmaps/{name}_position_adjustment.json">两阶段移动与回退原因</a></p>'
            cards.append(f'<article><h3>{html.escape(name)}</h3><p>视盘 {row["old_od_error_px"]:.1f} → {row["new_od_error_px"]:.1f}px；黄斑 {row["old_fovea_error_px"]:.1f} → {row["new_fovea_error_px"]:.1f}px</p><div class="pair"><figure><a href="{old_link}"><img loading="lazy" src="{old_link}"></a><figcaption>修改前</figcaption></figure><figure><a href="{new_link}"><img loading="lazy" src="{new_link}"></a><figcaption>修改后</figcaption></figure></div>{extra}</article>')
        return ''.join(cards)
    if case_ids is None:
        case_ids = (['IDRiD_231','IDRiD_309','IDRiD_348','IDRiD_289','IDRiD_001','IDRiD_017','IDRiD_033','IDRiD_384'] if is_v3 else ['IDRiD_001','IDRiD_017','IDRiD_033','IDRiD_384','IDRiD_005','IDRiD_055'])
        if is_v4:case_ids=['IDRiD_148','IDRiD_015','IDRiD_067','IDRiD_008','IDRiD_018','IDRiD_019','IDRiD_123','IDRiD_325']
        if is_v5:case_ids=['IDRiD_195','IDRiD_389','IDRiD_210','IDRiD_207','IDRiD_223','IDRiD_148','IDRiD_015','IDRiD_325']
    by_id={r['image_id']:r for r in rows}
    selected=[by_id[name] for name in case_ids if name in by_id]
    regressions=sorted([r for r in rows if r['fovea_improvement_px'] is not None and r['fovea_improvement_px'] < -1e-6],key=lambda r:r['fovea_improvement_px'])[:6]
    od_regressions=sorted([r for r in rows if r['od_improvement_px'] is not None and r['od_improvement_px'] < -1e-6],key=lambda r:r['od_improvement_px'])[:6]
    od_regression_content = gallery(od_regressions) if od_regressions else '<p>本批图未出现视盘误差增大（数值容差 1e-6 像素）。</p>'
    fovea_regression_content = gallery(regressions) if regressions else '<p>本批图未出现黄斑误差增大（数值容差 1e-6 像素）。这不保证其他数据也有相同表现。</p>'
    improvements=sorted([r for r in rows if r['fovea_improvement_px'] is not None and r['fovea_improvement_px']>1e-6],key=lambda r:r['fovea_improvement_px'],reverse=True)[:6]
    experiment_note=(f'<p>应用血管弓修正：{new_summary.get("arcade_applied_count",0)}/{len(rows)} 张；其余图使用原规则。视盘坐标逐图一致：{od_identical}。</p>' if is_v4 else '')
    if is_v5:
        experiment_note=f'<p>应用位置校正：{new_summary.get("calibration_applied_count",0)}/{len(rows)} 张；应用局部精定位：{new_summary.get("refinement_applied_count",0)}/{len(rows)} 张。视盘坐标逐图一致：{od_identical}。<a href="../ablation_v5/index.html">查看单项与组合对比</a>。</p><p>最大黄斑误差 {old_summary["fovea"]["max_px"]:.1f} → {new_summary["fovea"]["max_px"]:.1f}px；整体改善不代表每张图都会更准。</p>'
    if is_triple:
        experiment_note=f'<p>应用血管弓：{new_summary.get("arcade_applied_count",0)}/{len(rows)} 张；应用精定位：{new_summary.get("refinement_applied_count",0)}/{len(rows)} 张。视盘坐标逐图一致：{od_identical}。<a href="../combination_123/index.html">三项组合实验总表</a>。</p><p>最大误差 {old_summary["fovea"]["max_px"]:.1f} → {new_summary["fovea"]["max_px"]:.1f}px。以下同时展示改善与退化。</p>'
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{title}</title>
<style>body{{max-width:1250px;margin:36px auto;padding:0 24px;font:16px/1.65 "Microsoft YaHei",sans-serif;color:#243044}}table{{border-collapse:collapse;width:100%;margin:24px 0}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #ddd}}img{{max-width:100%}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}figure{{margin:0}}article{{margin:30px 0}}a{{color:#126c91}}</style>
<h1>{title}</h1><p>相同 {len(rows)} 张图，修改前后逐图配对。旧版结果已经查看，本次是回归对比，外部未见数据仍待后续测试。对照目录：{html.escape(before.name)} → {html.escape(after.name)}。</p>
<p>{changes}</p>
{experiment_note}
<p>黄色类圆形亮区是视盘候选，黄斑仍根据暗区和位置关系定位。响应分数不是概率，不能保证发现全部错误。</p>
<table><tr><th>中心</th><th>平均误差 px</th><th>中位误差 px</th><th>P90 px</th><th>≤2% FOV</th><th>≤5% FOV</th></tr>{''.join(metrics)}</table>
<p>FOV 阈值是项目自定实验指标，不是老师指定的达标要求。</p><p><a href="comparison.csv">逐图改进及退化数值</a> · <a href="comparison.json">完整统计</a> · <a href="../{after.name}/index.html">新版全部标记图</a></p>
<img src="error_comparison.png" alt="误差对比，位于对角线下方表示改善"><h2>指定排查案例</h2><p>这组是人工选定案例，不代表随机样本。</p>{gallery(selected)}
<h2>黄斑误差减少最多的案例</h2>{gallery(improvements)}<h2>视盘误差增大检查</h2>{od_regression_content}<h2>黄斑误差增大检查</h2>{fovea_regression_content}</html>'''
    (output/'index.html').write_text(page,encoding='utf8')
    for key in ['od','fovea']:
        a,b=old_summary[key],new_summary[key]
        print(key,'mean',a['mean_px'],'->',b['mean_px'],'median',a['median_px'],'->',b['median_px'],'5% FOV',a['success_at_0.05_fov'],'->',b['success_at_0.05_fov'])
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before',type=Path,default=Path('results/validation_v3'))
    parser.add_argument('--after',type=Path,default=Path('results/validation_v5'))
    parser.add_argument('--output',type=Path,default=Path('results/comparison_v5'))
    args=parser.parse_args();compare(args.before,args.after,args.output)
