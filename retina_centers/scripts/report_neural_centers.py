"""Compare traditional OD and previous fovea fusion with the new neural centers."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from verify_neural_centers import read
from retina_centers.reporting import write_csv


def main():
    output=ROOT/'results/comparison_neural_centers_v1';output.mkdir(exist_ok=True)
    before_dir=ROOT/'results/validation_heatmap_fusion_v1';after_dir=ROOT/'results/validation_neural_centers_v1'
    before=read(before_dir/'predictions.csv');after=read(after_dir/'predictions.csv');assert before.keys()==after.keys() and len(after)==330
    a=json.loads((before_dir/'summary.json').read_text(encoding='utf8'));b=json.loads((after_dir/'summary.json').read_text(encoding='utf8'))
    audit=json.loads((ROOT/'results/verification_neural_centers_v1.json').read_text(encoding='utf8'));config=b['frozen_configuration']
    differences=[]
    for n,r in after.items():
        record=dict(image_id=n)
        for key in ['od','fovea']:
            old=float(before[n][key+'_error_px']);new=float(r[key+'_error_px'])
            record.update({key+'_before_px':old,key+'_after_px':new,key+'_improvement_px':old-new})
        differences.append(record)
    write_csv(output/'comparison.csv',differences)
    counts={}
    for key in ['od','fovea']:
        counts[key]=dict(improved_over10=sum(r[key+'_improvement_px']>10 for r in differences),
                         worsened_over10=sum(r[key+'_improvement_px']<-10 for r in differences),
                         new_over5=[n for n in after if float(before[n][key+'_error_fov'])<=.05<float(after[n][key+'_error_fov'])],
                         corrected_over5=[n for n in after if float(after[n][key+'_error_fov'])<=.05<float(before[n][key+'_error_fov'])])
    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    for ax,key,title in zip(axes,['od','fovea'],['Optic disc','Fovea']):
        for rows,label,color in [(before,'Previous','#608ab3'),(after,'Neural centers','#148d77')]:
            e=np.sort([float(r[key+'_error_px']) for r in rows.values()]);ax.plot(e,np.arange(1,331)/330*100,label=label,color=color)
        ax.set(xlim=(0,210),ylim=(0,100),xlabel='Original-image error (px)',ylabel='Images within threshold (%)',title=title);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('N=330, same-image regression; both exported landmarks are now neural')
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    tr=[]
    for key,label in [('od','视盘'),('fovea','黄斑')]:
        for s,version in [(a[key],'此前'),(b[key],'当前')]:
            tr.append(f'<tr><td>{label}</td><td>{version}</td><td>{s["mean_px"]:.2f}</td><td>{s["median_px"]:.2f}</td><td>{s["p90_px"]:.2f}</td><td>{s["max_px"]:.2f}</td><td>{s["success_at_0.02_fov"]:.1%}</td><td>{s["success_at_0.05_fov"]:.1%}</td></tr>')
    def gallery(cases,key):
        cards=[]
        for r in cases:
            n=r['image_id'];left='../validation_heatmap_fusion_v1/'+before[n]['overlay_path'];right='../validation_neural_centers_v1/'+after[n]['overlay_path']
            cards.append(f'<article><h3>{n}：{r[key+"_before_px"]:.1f} → {r[key+"_after_px"]:.1f}px</h3><div class="pair"><figure><a href="{left}"><img loading="lazy" src="{left}"></a><figcaption>此前传统视盘＋网络黄斑</figcaption></figure><figure><a href="{right}"><img loading="lazy" src="{right}"></a><figcaption>当前网络视盘＋网络黄斑</figcaption></figure></div></article>')
        return ''.join(cards)
    od_changes=sorted(differences,key=lambda r:-r['od_improvement_px']);fovea_changes=sorted(differences,key=lambda r:-r['fovea_improvement_px'])
    subsets=[]
    for label,s in audit['filtered_evaluation'].items():
        title='排除训练重复图' if label=='no_training_image_duplicate' else '再去除回归集内部重复'
        subsets.append(f'<tr><td>{title}</td><td>{s["samples"]}</td><td>{s["previous"]["od"]["mean_px"]:.2f} → {s["current"]["od"]["mean_px"]:.2f}</td><td>{s["previous"]["fovea"]["mean_px"]:.2f} → {s["current"]["fovea"]["mean_px"]:.2f}</td></tr>')
    selection=''.join(f'<tr><td>{r["strength"]}</td><td>{r["mean_px"]:.2f}</td><td>{r["p90_px"]:.2f}</td><td>{r["max_px"]:.2f}</td></tr>' for r in config['development_scores'])
    payload=dict(samples=330,previous={k:a[k] for k in ['od','fovea']},current={k:b[k] for k in ['od','fovea']},changes=counts,
                 selected_configuration=config,filtered_evaluation=audit['filtered_evaluation'],
                 note='Model/strength frozen using development before this regression; previously reviewed images are not independent external testing')
    (output/'comparison.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>网络视盘更新与双中心对照</title><style>body{{max-width:1250px;margin:32px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}}table{{width:100%;border-collapse:collapse}}th,td{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}img{{max-width:100%}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}figure{{margin:0}}article{{margin:30px 0}}a{{color:#126c91}}</style>
<h1>正式视盘改为网络定位</h1><p>两个既有ResNet18 U-Net网络各预测原图与水平翻转图，融合四组双中心热图。现在直接解码视盘热图作为正式视盘中心，黄斑热图的位置先验也使用这个网络视盘。网络权重没有重训；原先仅作辅助训练的视盘头现在用于正式输出。原亮度、类圆形与粗血管视盘候选不参与新链路的中心计算。</p>
<p>FOV仍从图像的眼底区域估计，与此前逐图一致。网络只接受图像；不接收人工点、文件编号或历史预测。当前默认CLI、detect_centers接口、run_demo.bat和run_heatmap_fusion_demo.bat均已切换；NeuralCenterDetector适合批量复用。显式指定combined等传统模式可复现旧方法。</p>
<h2>330张同图回归结果</h2><p>330张图此前已经查看，不能当作未见独立测试。仅83张开发图参与训练与此次约束重新校准。当前33项测试通过，全部413张坐标/人工点/误差核对，{len(audit['full_pipeline_audit'])}张抽查从原图到结果；抽查禁止调用旧检测器并通过。</p>
<table><tr><th>中心</th><th>版本</th><th>均值px</th><th>中位px</th><th>P90px</th><th>最大px</th><th>≤2% FOV</th><th>≤5% FOV</th></tr>{''.join(tr)}</table>
<p>视盘{counts['od']['improved_over10']}张改善超过10px，{counts['od']['worsened_over10']}张退化超过10px。黄斑{counts['fovea']['improved_over10']}张改善超过10px，{counts['fovea']['worsened_over10']}张退化超过10px。黄斑最大误差从{a['fovea']['max_px']:.2f}增加到{b['fovea']['max_px']:.2f}px，需保留失败案例。新增超过5% FOV的黄斑图：{', '.join(counts['fovea']['new_over5']) or '无'}；改善到阈值内的图：{', '.join(counts['fovea']['corrected_over5']) or '无'}。</p>
<p><a href="comparison.csv">逐图变化</a> · <a href="comparison.json">完整统计</a> · <a href="../validation_neural_centers_v1/index.html">全部330张标记图</a> · <a href="../centers_all_413_neural_centers_v1.csv">413张中心坐标</a> · <a href="../neural_centers_cases_v1/index.html">网络视盘和黄斑热图解释</a> · <a href="../verification_neural_centers_v1.json">核对记录</a></p><img src="comparison.png" alt="更新前后的两中心误差分布">
<h2>开发折外校准</h2><p>保持相同五折和已有模型。对每个外层折，两个网络只训练该折的训练子集；用这两个网络对该训练子集预测视盘，拟合相对黄斑位移的宽松分布，再应用于该折未训练图。校准不使用其他折模型对本折训练图的预测，以免这些模型间接包含本折待测标签。最终配置使用全部83张开发图的最终模型预测重新拟合。</p>
<p>位置约束强度预先比较0、0.25、0.5、1，按开发折外黄斑平均误差选中{config['prior_strength']}。视盘折外平均{config['od_oof']['mean_px']:.2f}px，黄斑折外均值{config['selected_oof']['mean_px']:.2f}px。折外数据参与了选型，开发集最终拟合输出与折外成绩分别保留，均不能视为无偏外部成绩。</p>
<table><tr><th>位置约束强度</th><th>黄斑均值px</th><th>黄斑P90px</th><th>黄斑最大px</th></tr>{selection}</table>
<h2>重复图像补充统计</h2><p>原始数据中IDRiD_079与训练图IDRiD_279文件内容相同；83张开发图内部无重复。以下过滤只用于评价，不参与推理。</p><table><tr><th>子集</th><th>张数</th><th>视盘均值px：此前→当前</th><th>黄斑均值px：此前→当前</th></tr>{''.join(subsets)}</table>
<h2>视盘改善最大的4张</h2>{gallery(od_changes[:4],'od')}<h2>视盘退化最大的3张</h2>{gallery(list(reversed(od_changes[-3:])),'od')}<h2>黄斑改善最大的3张</h2>{gallery(fovea_changes[:3],'fovea')}<h2>黄斑退化最大的3张</h2>{gallery(list(reversed(fovea_changes[-3:])),'fovea')}
<p>绿色＋人工点，黄色×预测视盘，青色×预测黄斑。坐标均为原图零基(x,y)。5% FOV为项目自定统计阈值，本批约142px。热图峰值不是校准的正确概率。od_radius仅为FOV给出的兼容粗尺度，不是视盘分割边界，也不参与中心定位；对齐请使用两个中心及其距离。历史交付压缩包保留，新结果位于独立目录。</p></html>'''
    (output/'index.html').write_text(page,encoding='utf8')
    print(json.dumps(dict(previous=payload['previous'],current=payload['current'],changes=counts,
                          filtered={k:{'samples':v['samples'],'od_mean':v['current']['od']['mean_px'],'fovea_mean':v['current']['fovea']['mean_px']} for k,v in audit['filtered_evaluation'].items()}),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
