"""Report paired regression, development ablations, and both directions of change."""
from pathlib import Path
import csv,html,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from retina_centers.reporting import write_csv


def read(folder):
    records=list(csv.DictReader((ROOT/'results'/folder/'predictions.csv').open(encoding='utf-8-sig')))
    assert len(records)==len({r['image_id'] for r in records})
    return {r['image_id']:r for r in records}


def table_rows(scores,key):
    return ''.join(f'<tr><td>{html.escape(r[key])}</td><td>{r["mean_px"]:.2f}</td><td>{r["median_px"]:.2f}</td><td>{r["p90_px"]:.2f}</td><td>{r["max_px"]:.2f}</td></tr>' for r in scores)


def main():
    output=ROOT/'results/comparison_heatmap_fusion_v1';output.mkdir(exist_ok=True)
    config=json.loads((ROOT/'retina_centers/models/fovea_heatmap_fusion_v1/config.json').read_text(encoding='utf8'))
    audit=json.loads((ROOT/'results/verification_heatmap_fusion_v1.json').read_text(encoding='utf8'))
    methods=[('validation_123','传统1＋2＋3','Traditional 1+2+3','#ad902e'),
             ('validation_heatmap_anatomy_v1','此前：单模型＋位置约束','Single model + anatomy','#5989ac'),
             ('validation_heatmap_fusion_v1','本次：双模型＋翻转＋位置约束','Two models + flip + anatomy','#148d77')]
    rows={name:read(name) for name,*_ in methods};previous=rows[methods[1][0]];new=rows[methods[2][0]]
    assert previous.keys()==new.keys() and len(new)==330
    differences=[];metrics={};tr=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for folder,cn,en,color in methods:
        s=json.loads((ROOT/'results'/folder/'summary.json').read_text(encoding='utf8'))['fovea'];metrics[folder]=s
        errors=np.sort([float(r['fovea_error_px']) for r in rows[folder].values()])
        axes[0].plot(errors,np.arange(1,len(errors)+1)/len(errors)*100,label=en,color=color)
        fail=sum(float(r['fovea_error_fov'])>.05 for r in rows[folder].values())
        tr.append(f'<tr><td>{cn}</td><td>{s["mean_px"]:.2f}</td><td>{s["median_px"]:.2f}</td><td>{s["p90_px"]:.2f}</td><td>{s["max_px"]:.2f}</td><td>{s["success_at_0.02_fov"]:.1%}</td><td>{s["success_at_0.05_fov"]:.1%}</td><td>{fail}</td></tr>')
    for name,r in new.items():
        p=previous[name]
        for k in ['od_x','od_y','gt_od_x','gt_od_y','gt_fovea_x','gt_fovea_y']:
            assert float(p[k])==float(r[k]),(name,k)
        differences.append(dict(image_id=name,previous_error_px=float(p['fovea_error_px']),fusion_error_px=float(r['fovea_error_px']),
                                improvement_px=float(p['fovea_error_px'])-float(r['fovea_error_px'])))
    write_csv(output/'comparison.csv',differences)
    a=np.array([r['previous_error_px'] for r in differences]);b=np.array([r['fusion_error_px'] for r in differences]);limit=max(a.max(),b.max())*1.05
    axes[0].set(xlim=(0,220),ylim=(0,100),xlabel='Fovea error (original px)',ylabel='Images within threshold (%)');axes[0].grid(alpha=.2);axes[0].legend(fontsize=8)
    axes[1].scatter(a,b,s=12,alpha=.6,color='#148d77');axes[1].plot([0,limit],[0,limit],ls='--',lw=1,color='#888')
    axes[1].set(xlim=(0,limit),ylim=(0,limit),xlabel='Previous single-model error (px)',ylabel='Selected ensemble error (px)');axes[1].grid(alpha=.2)
    fig.suptitle('N=330, same-image regression; below diagonal = improved');fig.tight_layout();fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    counts=dict(improved_more_than_10px=sum(r['improvement_px']>10 for r in differences),
                worsened_more_than_10px=sum(r['improvement_px']<-10 for r in differences),
                new_over_5percent=[n for n in new if float(previous[n]['fovea_error_fov'])<=.05<float(new[n]['fovea_error_fov'])],
                corrected_over_5percent=[n for n in new if float(new[n]['fovea_error_fov'])<=.05<float(previous[n]['fovea_error_fov'])])
    def gallery(cases):
        result=[]
        for r in cases:
            n=r['image_id'];left='../validation_heatmap_anatomy_v1/'+previous[n]['overlay_path'];right='../validation_heatmap_fusion_v1/'+new[n]['overlay_path']
            result.append(f'<article><h3>{html.escape(n)}：{r["previous_error_px"]:.1f} → {r["fusion_error_px"]:.1f}px</h3><div class="pair"><figure><a href="{left}"><img loading="lazy" src="{left}"></a><figcaption>此前单模型</figcaption></figure><figure><a href="{right}"><img loading="lazy" src="{right}"></a><figcaption>本次融合</figcaption></figure></div></article>')
        return ''.join(result)
    changes=sorted(differences,key=lambda r:-r['improvement_px']);by_id={r['image_id']:r for r in differences}
    subset_rows=[]
    for label,s in audit['filtered_evaluation'].items():
        title='排除训练重复图' if label=='no_training_image_duplicate' else '再去除回归集内部重复'
        a=s['previous'];b=s['fusion']
        subset_rows.append(f'<tr><td>{title}</td><td>{s["samples"]}</td><td>{a["mean_px"]:.2f} → {b["mean_px"]:.2f}</td><td>{a["success_at_0.05_fov"]:.1%} → {b["success_at_0.05_fov"]:.1%}</td></tr>')
    payload=dict(samples=330,metrics=metrics,changes=counts,configuration=config,filtered_evaluation=audit['filtered_evaluation'],
                 caution='Previously reviewed same-image regression; OOF used for selection, not unbiased external performance',
                 inference='Image only; predicted OD and estimated FOV; no per-image exceptions or manual input points')
    (output/'comparison.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    header='<tr><th>方案</th><th>均值px</th><th>中位px</th><th>P90px</th><th>最大px</th></tr>'
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>黄斑多方法融合实验</title><style>body{{max-width:1280px;margin:36px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}img{{max-width:100%}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}figure{{margin:0}}article{{margin:28px 0}}a{{color:#126c91}}</style>
<h1>黄斑多方法融合实验</h1><p>选中组合：两个独立随机种子训练的ResNet18 U-Net，各预测原图和水平翻转图，共四张黄斑概率热图。翻转结果恢复到同一坐标系，平均热图后施加宽松视盘—黄斑位置先验，再解码峰值。融合发生在热图层面，避免直接平均两个相距很远的候选坐标。正式视盘输出沿用v3，逐图一致。</p>
<p>两个网络结构相同，第二个模型通过不同随机种子、初始化和增强形成差异，不能称作两种独立架构。另测试512/640多尺度、传统1＋2＋3坐标加权和有条件回退。开发折外数据未支持采用这些附加项。本次所选传统坐标权重为0；最终组合仍使用宽松位置先验。</p>
<h2>330张同图回归结果</h2><p>这批图此前已用于多轮观察，因此不能作为未见独立测试。仅83张开发图参与训练和五折选型；330张本轮评价前已固定模型与配置。下表全部是原图像素。2%、5% FOV为项目自定统计阈值，FOV定义为估计眼底包围框短边。</p>
<table><tr><th>黄斑方案</th><th>均值px</th><th>中位px</th><th>P90px</th><th>最大px</th><th>≤2% FOV</th><th>≤5% FOV</th><th>&gt;5%张数</th></tr>{''.join(tr)}</table>
<p>相对此前单模型，{counts['improved_more_than_10px']}张改善超过10px，{counts['worsened_more_than_10px']}张退化超过10px。新增越过5%阈值：{', '.join(counts['new_over_5percent']) or '无'}；从阈值外改善到阈值内：{', '.join(counts['corrected_over_5percent']) or '无'}。</p>
<p><a href="comparison.csv">逐图误差变化</a> · <a href="comparison.json">完整统计与固定配置</a> · <a href="../validation_heatmap_fusion_v1/index.html">全部330张标记图</a> · <a href="../centers_all_413_heatmap_fusion_v1.csv">全部413张坐标</a> · <a href="../heatmap_fusion_cases_v1/index.html">融合热图解释</a> · <a href="../verification_heatmap_fusion_v1.json">核对记录</a></p>
<img src="comparison.png" alt="累计误差分布和逐图配对变化"><h2>重复图像补充统计</h2><p>原始数据中IDRiD_079与训练图IDRiD_279文件内容相同，83张开发图内部无重复。330张结果保留用于历史配对，并额外报告以下去重子集。该过滤仅用于统计，不参与推理。</p><table><tr><th>子集</th><th>张数</th><th>均值px：此前→本次</th><th>≤5% FOV：此前→本次</th></tr>{''.join(subset_rows)}</table>
<h2>83张开发图的五折选型</h2><p>A、B均在相同五折上产生未参与对应模型训练的预测，位置先验也只拟合各折训练部分。比较规则预先固定：先找最低平均误差，在其0.5px以内的候选中选P90较低者。先选热图组合，再比较传统坐标融合。选中热图组 {config['group']}、传统融合 {config['point_recipe']['name']}。选择后用全部83张拟合最终网络。以下分数参与过选型，不能视为无偏效果估计；开发集最终拟合输出也不能代替折外成绩。</p>
<table>{header}{table_rows(config['group_scores'],'group')}</table><p>a512、b512：单模型；ab512：双模型；multiscale：512/640；ab_flip：双模型各做原图与翻转。</p>
<table>{header}{table_rows(config['recipe_scores'],'recipe')}</table><p>fixed：传统坐标所占权重；uncertain：仅在成员分歧大于0.05倍FOV半径且与传统点相距大于0.10倍FOV半径时融合。这两个条件在本批开发折外预测中均未同时触发，故与不混合得分相同，不能据此声称回退已得到验证。成员分歧和热图峰值均不是校准的正确概率。</p>
<h2>此前大误差案例</h2>{gallery([by_id[n] for n in ['IDRiD_005','IDRiD_015','IDRiD_148']])}
<h2>改善最大的6张</h2>{gallery(changes[:6])}<h2>退化最大的6张</h2>{gallery(list(reversed(changes[-6:])))}
<p>绿色＋人工点，黄色×预测视盘，青色×预测黄斑。人工点仅在预测后用于评价和画图。未测试外部大数据集；原1＋2＋3交付包与原默认入口保留。</p></html>'''
    (output/'index.html').write_text(page,encoding='utf8')
    print(json.dumps(dict(metrics=metrics,changes=counts,filtered_evaluation={k:{'samples':v['samples'],'previous_mean':v['previous']['mean_px'],'fusion_mean':v['fusion']['mean_px']} for k,v in audit['filtered_evaluation'].items()}),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
