"""Build paired metrics and cases for the frozen learned-fovea experiment."""
from pathlib import Path
import csv,hashlib,html,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    rows=list(csv.DictReader((path/'predictions.csv').open(encoding='utf-8-sig')))
    assert len(rows)==len({r['image_id'] for r in rows})
    return {r['image_id']:r for r in rows}


def main():
    root=Path('results');output=root/'comparison_heatmap_v1';output.mkdir(exist_ok=True)
    names=[('validation_123','1＋2＋3','Traditional 1+2+3','#a78325'),
           ('validation_heatmap_v1','整图热图（无约束）','Learned heatmap','#5084a4'),
           ('validation_heatmap_anatomy_v1','热图＋宽松位置约束','Heatmap + anatomy','#148d77')]
    rows={folder:read(root/folder) for folder,_,_,_ in names}
    old=rows['validation_123'];new=rows['validation_heatmap_anatomy_v1'];assert old.keys()==new.keys() and len(new)==330
    differences=[]
    for name in new:
        a=old[name];b=new[name]
        for k in ['od_x','od_y','gt_od_x','gt_od_y','gt_fovea_x','gt_fovea_y']:
            assert float(a[k])==float(b[k]),(name,k)
        for key in ['od','fovea']:
            point=np.array([float(b[key+'_x']),float(b[key+'_y'])]);gt=np.array([float(b['gt_'+key+'_x']),float(b['gt_'+key+'_y'])])
            assert 0<=point[0]<float(b['width']) and 0<=point[1]<float(b['height'])
            np.testing.assert_allclose(np.linalg.norm(point-gt),float(b[key+'_error_px']),atol=1e-8)
        differences.append(dict(image_id=name,old_error_px=float(a['fovea_error_px']),new_error_px=float(b['fovea_error_px']),
                                improvement_px=float(a['fovea_error_px'])-float(b['fovea_error_px'])))
    with (output/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(differences[0]));w.writeheader();w.writerows(differences)
    metric_rows=[];summaries={};fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for folder,cn,en,color in names:
        summary=json.loads((root/folder/'summary.json').read_text(encoding='utf8'));s=summary['fovea'];summaries[folder]=s
        metric_rows.append(f'<tr><td>{cn}</td><td>{s["mean_px"]:.2f}</td><td>{s["median_px"]:.2f}</td><td>{s["p90_px"]:.2f}</td><td>{s["max_px"]:.2f}</td><td>{s["success_at_0.02_fov"]:.1%}</td><td>{s["success_at_0.05_fov"]:.1%}</td></tr>')
        e=np.sort([float(r['fovea_error_px']) for r in rows[folder].values()])
        axes[0].plot(e,np.arange(1,len(e)+1)/len(e)*100,label=en,color=color)
    axes[0].set(xlim=(0,max(220,np.percentile([float(r['fovea_error_px']) for r in new.values()],98))),ylim=(0,100),xlabel='Fovea error (original px)',ylabel='Images within threshold (%)');axes[0].grid(alpha=.2);axes[0].legend()
    a=np.array([r['old_error_px'] for r in differences]);b=np.array([r['new_error_px'] for r in differences]);limit=max(a.max(),b.max())*1.05
    axes[1].scatter(a,b,s=12,alpha=.6,color='#148d77');axes[1].plot([0,limit],[0,limit],ls='--',lw=1,color='#888')
    axes[1].set(xlabel='1+2+3 error (px)',ylabel='Learned selected error (px)',xlim=(0,limit),ylim=(0,limit));axes[1].grid(alpha=.2)
    fig.suptitle('N=330, same-image regression; below diagonal = improved')
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    def gallery(cases):
        cards=[]
        for r in cases:
            name=r['image_id'];aa=old[name]['overlay_path'];bb=new[name]['overlay_path']
            cards.append(f'<article><h3>{html.escape(name)}：{r["old_error_px"]:.1f} → {r["new_error_px"]:.1f}px</h3><div class="pair"><figure><a href="../validation_123/{aa}"><img loading="lazy" src="../validation_123/{aa}"></a><figcaption>原1＋2＋3</figcaption></figure><figure><a href="../validation_heatmap_anatomy_v1/{bb}"><img loading="lazy" src="../validation_heatmap_anatomy_v1/{bb}"></a><figcaption>学习式方案</figcaption></figure></div></article>')
        return ''.join(cards)
    by_id={r['image_id']:r for r in differences}
    specific=[by_id[n] for n in ['IDRiD_148','IDRiD_015','IDRiD_275','IDRiD_022','IDRiD_325']]
    improved=sorted(differences,key=lambda r:-r['improvement_px'])[:6];worsened=sorted(differences,key=lambda r:r['improvement_px'])[:6]
    counts=dict(improved_more_than_10px=sum(r['improvement_px']>10 for r in differences),worsened_more_than_10px=sum(r['improvement_px']<-10 for r in differences))
    config=json.loads(Path('retina_centers/models/fovea_heatmap_v1/config.json').read_text(encoding='utf8'))
    curve,ax=plt.subplots(figsize=(8,4))
    for method,label in [('plain','Single view'),('flip','Horizontal flip TTA')]:
        values=[r for r in config['epoch_tta_scores'] if r['augmentation']==method]
        ax.plot([r['epoch'] for r in values],[r['mean_px'] for r in values],marker='o',label=label)
    ax.axvline(config['selected_epoch'],ls='--',color='#888',label='Selected epoch')
    ax.set(xlabel='Training epoch',ylabel='5-fold OOF mean error (original px)',title='Development-only checkpoint selection, N=83')
    ax.grid(alpha=.2);ax.legend();curve.tight_layout();curve.savefig(output/'development_selection.png',dpi=160);plt.close(curve)
    refinement_rows=''.join(f'<tr><td>{r["blend"]}</td><td>{r["mean_px"]:.2f}</td><td>{r["median_px"]:.2f}</td><td>{r["p90_px"]:.2f}</td></tr>' for r in config['refinement_scores'])
    anatomy=json.loads(Path('retina_centers/models/fovea_heatmap_anatomy_v1/config.json').read_text(encoding='utf8'))
    audit=json.loads((root/'verification_heatmap_anatomy_v1.json').read_text(encoding='utf8'))
    subset_rows=[]
    for label,s in audit['filtered_evaluation'].items():
        title='排除训练重复图' if label=='no_training_image_duplicate' else '再去除回归集内部重复'
        a=s['traditional_fovea'];b=s['learned_fovea']
        subset_rows.append(f'<tr><td>{title}</td><td>{s["samples"]}</td><td>{a["mean_px"]:.2f} → {b["mean_px"]:.2f}</td><td>{a["success_at_0.05_fov"]:.1%} → {b["success_at_0.05_fov"]:.1%}</td></tr>')
    payload=dict(samples=330,metrics=summaries,changes=counts,optic_disc_unchanged=True,selected_configuration=config,anatomy_configuration=anatomy,
                 model_sha256=hashlib.sha256(Path('retina_centers/models/fovea_heatmap_v1/model.pt').read_bytes()).hexdigest(),
                 note='Development-only model fitting/selection; previously reviewed validation images are regression, not independent test')
    (output/'comparison.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>学习式黄斑定位与传统方法对照</title><style>body{{max-width:1250px;margin:36px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}}table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #ddd}}img{{max-width:100%}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}figure{{margin:0}}article{{margin:30px 0}}a{{color:#126c91}}</style>
<h1>学习式黄斑定位与原1＋2＋3对照</h1><p>整图ResNet18 U-Net输出黄斑热图及训练辅助视盘热图。正式视盘输出沿用v3并逐图一致。仅使用ImageNet预训练骨干和83张开发图的人工点；没有使用已在IDRiD上训练的定位权重。</p>
<p>首次无约束网络的回归尾部错误提示需检查全图假峰值，因此补充宽松视盘—黄斑位置先验。先验参数及强度只在83张开发图的相同五折内拟合与选择，再固定到330张；这一研究方向受到首次回归观察启发，仍属迭代回归，不能宣称全程未见测试。宽松先验不接收人工点作为推理输入，也不按图像编号设置例外。</p>
<p>五折开发预测用于选择训练轮数、水平翻转集成及局部精定位混合幅度。选择后用全部83张拟合最终模型，冻结后计算本批330张结果。开发选型分数不是无偏外部效果估计；330张此前已查看，因此属于同图回归，外部更大数据集未测试。</p>
<p>文件哈希审计发现原数据有重复图像：回归图IDRiD_079与训练图IDRiD_279内容相同。以下330张表格用于与历史结果配对，另报告排除该图和进一步去重的子集；83张开发图内部无文件内容重复。</p>
<table><tr><th>黄斑方案</th><th>均值 px</th><th>中位 px</th><th>P90 px</th><th>最大 px</th><th>≤2% FOV</th><th>≤5% FOV</th></tr>{''.join(metric_rows)}</table>
<p>相对原方法，{counts['improved_more_than_10px']}张减少超过10px，{counts['worsened_more_than_10px']}张增加超过10px。全部坐标是原图像素，FOV阈值由项目自定。热图评分不是校准的定位正确概率。</p>
<p><a href="comparison.csv">逐图差值</a> · <a href="comparison.json">统计及固定配置</a> · <a href="../validation_heatmap_anatomy_v1/index.html">全部学习式标记图</a> · <a href="../validation_heatmap_v1/index.html">无约束整图热图结果</a></p>
<img src="comparison.png" alt="误差分布与配对比较"><h2>排除图像内容重叠的补充统计</h2><table><tr><th>子集</th><th>张数</th><th>均值 px：旧→新</th><th>≤5% FOV：旧→新</th></tr>{''.join(subset_rows)}</table><p><a href="../verification_heatmap_anatomy_v1.json">哈希、完整流程与子集核对记录</a> · <a href="../heatmap_anatomy_cases_v1/index.html">实际学习热图解释图</a></p><h2>83张开发图的选型依据</h2><p>选择第{config['selected_epoch']}轮，水平翻转集成：{config['flip_tta']}，局部精定位混合强度：{config['refinement_blend']}。宽松先验强度{anatomy['strength']}，开发折外均值{min(r['mean_px'] for r in anatomy['development_scores']):.2f}px。以下均为开发折外结果，用于选型。</p><img src="development_selection.png" alt="开发折外误差随轮数变化"><table><tr><th>局部精定位混合</th><th>均值 px</th><th>中位 px</th><th>P90 px</th></tr>{refinement_rows}</table><h2>此前的大误差案例</h2>{gallery(specific)}<h2>改善最大的案例</h2>{gallery(improved)}<h2>退化最大的案例</h2>{gallery(worsened)}</html>'''
    (output/'index.html').write_text(page,encoding='utf8')
    print(json.dumps(dict(metrics=summaries,changes=counts),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
