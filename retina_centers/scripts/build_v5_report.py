"""Build an ablation report from frozen development and regression outputs."""
import csv
import html
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from retina_centers.detector import read_image,write_image
from retina_centers.position_prior import load_position_model


def main():
    root=Path('results');output=root/'ablation_v5';output.mkdir(exist_ok=True)
    model=load_position_model()
    configs=[('baseline','v3 原规则','validation_v3','baseline','#68788d'),
             ('arcade','优先1：血管弓方向','validation_v4',None,'#cf9318'),
             ('learned','优先2：相对位置校正','validation_v5_learned','learned','#a758ad'),
             ('refine','优先3：原图局部精定位','validation_v5_refine','refine_1.0','#20896c'),
             ('combined','优先2＋3（默认）','validation_v5','combined_1.0','#1674b4')]
    summaries=[];lines=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for method,label,folder,cv_key,color in configs:
        summary=json.loads((root/folder/'summary.json').read_text(encoding='utf8'))
        s=summary['fovea'];rows=list(csv.DictReader((root/folder/'predictions.csv').open(encoding='utf-8-sig')))
        cv=model['development_ablation'].get(cv_key,{})
        cv_text=f'{cv["mean"]:.2f}' if cv else '—'
        summaries.append(dict(method=method,label=label,folder=folder,development_oof=cv,regression=s))
        lines.append(f'<tr><td><a href="../{folder}/index.html">{label}</a></td><td>{cv_text}</td><td>{s["mean_px"]:.2f}</td><td>{s["median_px"]:.2f}</td><td>{s["p90_px"]:.2f}</td><td>{s["max_px"]:.2f}</td><td>{s["success_at_0.02_fov"]:.1%}</td><td>{s["success_at_0.05_fov"]:.1%}</td></tr>')
        values=np.sort([float(r['fovea_error_px']) for r in rows])
        axes[0].plot(values,np.arange(1,len(values)+1)/len(values)*100,label=method,color=color,lw=2 if method=='combined' else 1.4)
        axes[1].bar(method,s['mean_px'],color=color)
    axes[0].set(xlim=(0,250),ylim=(0,100),xlabel='Fovea error (original px)',ylabel='Images within error threshold (%)')
    axes[0].grid(alpha=.2);axes[0].legend()
    axes[1].set(ylabel='Mean fovea error (original px)');axes[1].tick_params(axis='x',rotation=30)
    axes[1].grid(axis='y',alpha=.2)
    fig.suptitle('Same-image regression comparison, N=330 (previously reviewed images)')
    fig.tight_layout();fig.savefig(output/'ablation.png',dpi=160);plt.close(fig)
    (output/'ablation.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf8')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>黄斑优化单项与组合对比 v5</title>
<style>body{max-width:1250px;margin:36px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}table{border-collapse:collapse;width:100%;margin:24px 0}td,th{padding:10px;text-align:left;border-bottom:1px solid #ddd}img{max-width:100%}a{color:#126c91}code{background:#eef2f6;padding:2px 5px}</style>
<h1>黄斑优化：单项与组合对比 v5</h1>
<p>相对位置回归仅使用固定的 83 张 development 图训练。先做五折折外预测，并在开发阶段比较校正强度和精定位混合强度；确定组合方案后冻结参数，再对原 330 张 validation 图做同图回归对比。这些图此前已查看，不能视为未见独立测试。83 张的折外分数同时用于选型，不是无偏外部效果估计。</p>
<table><tr><th>方案</th><th>83 张折外均值 px</th><th>330 张均值 px</th><th>中位 px</th><th>P90 px</th><th>最大 px</th><th>≤2% FOV</th><th>≤5% FOV</th></tr>'''+''.join(lines)+'''</table>
<p>默认 combined 由开发阶段的平均误差选定。它的回归均值与中位误差最低；refine 的 ≤5% FOV 略高（311/330，对比 combined 的 309/330）。所有方案的视盘坐标与 v3 逐图一致。最大误差仍较大，组合方案在少数图上会退化。</p>
<img src="ablation.png" alt="累计误差分布与平均误差对比">
<h2>两项改进如何工作</h2>
<p>优先2：将粗黄斑候选相对预测视盘的位移除以估计 FOV 半径，并统一左右眼方向；小型岭回归学习二维位置残差，单次移动最多 0.15 个半径。它校正的是图像候选的系统偏差，不是直接输出一个固定位置。直接收紧统计先验的初次尝试在开发集反而更差（最佳均值 96.1px，对照 91.0px），因此没有采用。</p>
<p>优先3：在原图候选附近裁剪局部图，而不是继续依赖整图缩小后的像素。绿色通道闭运算减轻细血管影响，比较三个尺度的局部暗区响应，并检查暗斑形状、搜索边界和多尺度一致性。证据不足则保留输入点。局部裁剪最大边长 768；搜索半径约为 FOV 半径的 7.5%。</p>
<p>运行时只传图像和预测坐标，不读取该图人工点，不按文件名设置例外。模型随源码提供，无需在使用时训练。血管弓方案保持独立可选，当前组合方案以 v3 粗定位为起点，没有叠加方向实验。</p>
<h2>逐图查看与复现</h2>
<p><a href="../comparison_v5/index.html">v3 与组合方案左右对照、改善与退化排序</a> · <a href="../validation_v5/index.html">组合方案全部标记图</a> · <a href="../verification_v5.json">输出核对与完整流程抽查</a> · <a href="../centers_all_413_v5.csv">全部 413 张坐标（保留划分）</a> · <a href="ablation.json">原始统计</a></p>
<p>评估复用了 v3 的视盘与粗黄斑坐标，三个后续方案使用与正式检测相同的后处理函数；完整检测流程另抽查随机样本及改善、退化、大误差案例。计时包含三种方案及图片输出，不能当成单一方案速度比较。</p>
<pre>python -m retina_centers evaluate --split validation --fovea-method combined --output results/current_combined
python -m retina_centers evaluate --split validation --fovea-method refine --output results/current_refine
python -m unittest discover -s tests -v</pre>
<p>人工点：绿色 ＋；预测视盘：黄色 ×；预测黄斑：青色 ×。局部精定位解释图中的品红 ＋ 是阶段输入，青色 × 是阶段输出，均非人工标注。</p>
<p>FOV 是可见眼底视野的估计直径。本批图约为 2842 原图像素，≤5% FOV 约等于误差 ≤142 像素。2%、5% 等阈值是项目自定对比指标，课程 PPT 没有指定此达标线。外部更大数据集测试仍待后续开展。</p></html>'''
    (output/'index.html').write_text(page,encoding='utf8')
    # A scientific comparison artifact for the coursework write-up. These
    # evaluation crops explicitly use annotations for display only.
    truth={r['image_id']:r for r in csv.DictReader(Path('data/idrid/annotations.csv').open(encoding='utf-8-sig'))}
    old={r['image_id']:r for r in csv.DictReader((root/'validation_v3/predictions.csv').open(encoding='utf-8-sig'))}
    new={r['image_id']:r for r in csv.DictReader((root/'validation_v5/predictions.csv').open(encoding='utf-8-sig'))}
    panel_rows=[]
    for name in ['IDRiD_195','IDRiD_207','IDRiD_148']:
        g=truth[name];image=read_image(Path('data/idrid')/g['image_path'])
        gt=np.array([float(g['fovea_x']),float(g['fovea_y'])]);a=old[name];b=new[name]
        points=np.array([gt,[float(a['fovea_x']),float(a['fovea_y'])],[float(b['fovea_x']),float(b['fovea_y'])]])
        center=(points.min(0)+points.max(0))/2;half=max(190,float(np.ptp(points,axis=0).max())/2+80)
        x0,y0=np.maximum([0,0],np.floor(center-half)).astype(int);x1,y1=np.minimum(image.shape[1::-1],np.ceil(center+half)).astype(int)
        panels=[]
        for r,label in [(a,'v3'),(b,'v5 combined')]:
            patch=image[y0:y1,x0:x1].copy();hh,ww=patch.shape[:2];factor=430/max(hh,ww)
            patch=cv2.resize(patch,(round(ww*factor),round(hh*factor)))
            canvas=np.full((490,450,3),24,np.uint8);canvas[:patch.shape[0],:patch.shape[1]]=patch
            for point,color,marker in [(gt,(70,255,70),cv2.MARKER_CROSS),
                                       ([float(r['fovea_x']),float(r['fovea_y'])],(255,220,0),cv2.MARKER_TILTED_CROSS)]:
                pos=tuple(np.round((np.asarray(point)-[x0,y0])*factor).astype(int))
                cv2.drawMarker(canvas,pos,color,marker,21,2,cv2.LINE_AA)
            cv2.putText(canvas,f'{name} / {label} / {float(r["fovea_error_px"]):.1f}px',(8,452),cv2.FONT_HERSHEY_SIMPLEX,.52,(240,240,240),1,cv2.LINE_AA)
            cv2.putText(canvas,'Green +: annotation; cyan x: predicted',(8,478),cv2.FONT_HERSHEY_SIMPLEX,.49,(220,220,220),1,cv2.LINE_AA)
            panels.append(canvas)
        panel_rows.append(np.hstack(panels))
    write_image(Path('docs/fovea_comparison_v5.jpg'),np.vstack(panel_rows))
    print('Created',output/'index.html',flush=True)


if __name__=='__main__':main()
