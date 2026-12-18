"""Render a static Chinese comparison from the checked, paired outputs."""
from pathlib import Path
import json
H=Path(__file__).resolve().parent
def read(path):return json.loads((H/path).read_text(encoding='utf-8-sig'))
s=read('rerun/results/summary.json')
verification=read('verification.json')
ex=read('rerun/examples/summary.json')
old=read('../basic_center_comparison/summary.json')['stats']['all413']
stress=read('rerun/results/stress.json')['summary']
versions=dict(old='原基础部分',full='全部融合',recalibrated='全部融合＋重新校准')
methods=dict(pilot='初始 PCA',quality='仅第一阶段',robust='仅第二阶段',both='第一＋第二阶段',conservative='补充保守版')
def pct(x):return f'{x*100:.3f}%'
def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in headers.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def result(group):
    a=s[group]
    rows=[]
    for k,n in versions.items():
        b=a[k]['both']
        rows.append([n,*[f'{b[t]:.5f}' for t in ('dice','ap')],pct(b['recall']),pct(b['precision']),f"{b['shared_dice']:.5f}"])
    d=a['full_minus_old']['dice']
    lo,hi=d['ci95']
    return table('基础输入|Dice ↑|AP ↑|召回率 ↑|精确率 ↑|共同区域 Dice ↑',rows)+f"""<p>固定校准时，Dice 平均变化 <b>{d['diff']:+.5f}</b>。{d['higher']} 张上升，{d['lower']} 张下降，{d['ties']} 张持平。按图配对重采样的 95% 区间为 [{lo:+.5f}, {hi:+.5f}]。两版共同覆盖原视野的 {pct(a['common_fov'])}。</p>"""
def normal():
    data=s['round_holdout']
    return table('基础输入|全视野 ↓|视盘邻域 ↓|血管填充区 ↓|视野边缘 ↓|共同区域 ↓',[[label,*[pct(data[k]['both'][zone+'_fpr']) for zone in ['field','disc','vessel_repair','edge','shared']]] for k,label in versions.items()])
def arms():
    rows=[]
    for arm,label in methods.items():
        vals=[]
        for group in ['lesion_dev','lesion_confirm','DDR']:
            vals.extend(f"{s[group][k][arm]['dice']:.5f}" for k in versions)
        rows.append([label,*vals])
    return table('平均 Dice|80 原|80 融|80 校|40 原|40 融|40 校|120 原|120 融|120 校',rows)
def geometry():
    return table('方案|视盘均值|黄斑均值|黄斑最大|黄斑 ≤5% FOV|对齐后双中心均值',[
      [label,f"{old[k]['od']['mean']:.2f}",f"{old[k]['fovea']['mean']:.2f}",f"{old[k]['fovea']['maximum']:.2f}",str(old[k]['fovea']['pass_count'])+'/413',f"{old[k]['joint_aligned']['mean']:.3f}"] for k,label in [('original','原版'),('stage1','仅微调'),('selective','仅纠偏'),('fusion','三路自动'),('proposals','全部融合')]])
def cases():
    rows=[]
    for id,r in ex.items():
        num=id[-3:]
        rows.append([f'<a href="#case{num}">{num}</a>',f"{r['original_fovea']:.2f}",f"{r['proposals_fovea']:.2f}",f"{r['original_joint_aligned']:.2f}",f"{r['proposals_joint_aligned']:.2f}",pct(r['before_area']),pct(r['after_area'])])
    return table('图号|黄斑原误差|黄斑新误差|对齐原误差|对齐新误差|原候选面积占比|新候选面积占比',rows)
def gallery():
    out=''
    for num in ['081','089','115','022','035']:
        folder='rerun/examples/teacher_'+num+'/'
        out+=f'<article id="case{num}"><h3>{num}　<span>共同视野中 {pct(ex["teacher_"+num]["difference"])} 的像素改变了候选判断</span></h3><div class="pictures">'
        for key,name in [('filled','新输入 · 血管填充后'),('before','原版 PCA 响应'),('after','全部融合 PCA 响应')]:
            image=folder+key+'.png'
            assert (H/image).exists()
            out+=f'<figure><a href="{image}"><img src="{image}" alt="{num} {name}"></a><figcaption>{name}</figcaption></figure>'
        out+='</div></article>'
    return out
def robustness():
    return table('模拟干扰|初始 PCA|仅第一阶段|仅第二阶段|第一＋第二阶段',[[name,*[pct(stress[k][arm]) for arm in list(methods)[:4]]] for k,name in [('fovea_5pct','黄斑偏移 5% 视野直径'),('missing_fill','半幅血管漏填'),('channel_shift','颜色通道偏移')]])
def heading(key):
    d=s[key]['full_minus_old']['dice']
    return '本轮未看到稳定提升' if d['ci95'][0]<=0<=d['ci95'][1] else ('本轮平均分提高' if d['diff']>0 else '本轮平均分下降')
total=s['DDR']
photos=[r for r in read('rerun/results/per_photo.json') if r['role'].startswith('lesion')]
missed={v:sum(row[v]['both']['tp']==0 for row in photos) for v in versions}
assert len(photos)==120 and verification['paired']==152
assert all(row['full']['both']['tp']+row['full']['both']['fp']>0 for row in photos)
ci=total['full_minus_old']['shared_dice']['ci95']
old_dice=total['old']['both']['dice']
new_dice=total['full']['both']['dice']
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>全部融合与 PCA 病灶定位对照</title>
<style>
*{{box-sizing:border-box}}body{{background:#eff3f5;color:#142f40;font:16px/1.75 "Microsoft YaHei",sans-serif;margin:0}} main{{max-width:1120px;margin:auto;padding:24px 16px}}section,header{{padding:24px 30px;background:white;border-radius:15px;margin:18px 0}}header{{background:#113447;color:#f4fbff}}h1,h2,h3{{margin:6px 0 12px;line-height:1.45}}h1{{font-size:29px}}h2{{font-size:22px}}p{{margin:10px 0}}header small,header strong{{color:#88e4c9}}a{{color:#006c80}}nav a{{margin-right:16px;white-space:nowrap}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}}td,th{{padding:10px;text-align:right;border-bottom:1px solid #dbe5e9}}th{{background:#eef5f6}}td:first-child,th:first-child{{text-align:left}}tr:hover{{background:#edf9f4}}.pictures{{display:grid;gap:12px;grid-template-columns:repeat(3,1fr)}}figure{{margin:0;text-align:center}}img{{display:block;width:100%;border-radius:6px;background:black}}figcaption,span,small{{font-size:14px;color:#4c6576;font-weight:400}}article{{padding-top:18px}}summary{{cursor:pointer;font-weight:700}}@media(max-width:650px){{.pictures{{grid-template-columns:1fr}}section,header{{padding:16px}}h1{{font-size:23px}}}}
</style><main>
<nav><a href="../项目总览.html">项目总览</a><a href="#score">病灶检测</a><a href="#normal">正常图误报</a><a href="#cases">五张困难图</a><a href="#method">复现与数据</a></nav>
<header><small>眼底图像处理　/　基础部分与拓展第一、二阶段　/　2026-12-13</small>
<h1>双中心定位改善，PCA {heading('DDR')}</h1>
<p>120 张带病灶标注的照片，联合 PCA 平均 Dice 从 <strong>{old_dice:.5f}</strong> 变为 <strong>{new_dice:.5f}</strong>。老师的五张大偏差图全部得到纠正，其中三张回到 5% 视野直径以内。</p>
<p>两组图回答不同问题。五张困难图只有中心坐标可用于本次评价。120 张病灶图中，118 张双中心坐标有微调，12 张进入额外复核，均未采用大幅纠偏。因此无法由这批分数推断五张困难图的病灶检出率。</p></header>
<section id="score"><h2>同一批照片，病灶轮廓重合了多少</h2>
<p>第一阶段检查中心、颜色和血管填充，第二阶段估计正常背景。以下均比较两个阶段合用的结果。前两行沿用同一套模型、空间噪声和阈值，第三行仅用相同的 64 张正常图更新空间噪声与阈值。</p>
<h3>120 张 DDR 合计</h3>{result('DDR')}
<p>把两版都映射到原画布后，共同区域的差值区间为 [{ci[0]:+.5f}, {ci[1]:+.5f}]，仍包含零。锁定原校准后，病灶像素召回率略有上升，精确率下降。候选与标注完全不重合的图从 {missed['old']} 张减少到 {missed['full']} 张。这 {missed['full']} 张都产生了候选，值得优先排查候选落在哪里。</p>
<h3>40 张原确认图</h3>{result('lesion_confirm')}<h3>80 张开发图</h3>{result('lesion_dev')}
<p>Dice 越高，预测和标注越重合。召回率看标注像素找回多少，精确率看候选像素有多少落在标注内。AP 衡量多个阈值下的区分能力。逐图计算再取平均，未覆盖的像素按零响应计入。</p>
<details><summary>拆开看各阶段的贡献</summary>{arms()}<p>原为上一轮基础输入，融为全部融合，校为全部融合后重新校准。微调已前移到基础部分，所以新输入的各分支都使用修正后的对齐图。保守版单独列出供对照。</p></details></section>
<section id="normal"><h2>32 张 RFMiD 正常图上的误报</h2>{normal()}
<p>每个区域内被标成候选的像素占比越低越好。视盘邻域取画布中心定位点周围 36 像素，视野边缘取 12 像素内。修复区域随血管掩膜变化。</p>
<details><summary>96 次模拟干扰后的判断变化</summary>{robustness()}<p>每张正常图分别施加三种干扰。保持定位网络的风险判断不变，在融合之后注入误差，统计两版有效内区中候选判断翻转的像素比例。数值越小表示对该干扰越稳定，不能代替病灶检测精度。</p></details></section>
<section id="cases"><h2>老师的图像上，定位改善了多少</h2>{geometry()}
<p>按 413 份文件统计，去重后有 408 张。沿用已核验的原图预测，逐项核对五种坐标选择。误差单位为像素，对齐误差在 1024 × 762 画布上计算。黄斑有 200 份改善、179 份变差、34 份不变，最大新增误差 5.38 像素。没有新增超出 5% 的图。</p>
{cases()}<p>五张均从原图重新完成两版处理。081 与 089 已采纳有分歧的建议点，并保留提醒。两张响应图映射到同一画布，按同一阈值显示，亮色表示偏离估计背景较大。候选变多或变少都不能直接判断对错。</p>
{gallery()}</section>
<section id="method"><h2>结果的适用范围与复现</h2>
<p>这次没有重训 PCA。复用 124 张正常图拟合的背景模型，以及此前主网络和五视图预测。重新运行融合决策、坐标变换、颜色归一化、血管提取和填充、质量检查与背景估计。32 张用于估计噪声，另 32 张用于设阈值，与评分图分开。</p>
<p>主评价把原标注分别映射到各自的画布。共同区域复核将新二值候选最近邻映射回旧画布，固定同一份标注，只算两版视野交集。95% 区间由 10,000 次逐图配对重采样计算。数据曾用于先前实验，结果仅作同图对照。这里的 PCA 分数与另含监督出血分支的区域融合实验分开统计。</p>
<nav><a href="centers_413.csv">正式坐标</a><a href="../basic_center_comparison/paired_413.csv">定位对照</a><a href="rerun/results/per_photo.csv">逐图分数</a><a href="rerun/results/summary.json">完整统计</a><a href="verification.json">核验记录</a><a href="README.md">运行说明</a></nav></section></main></html>"""
(H/'index.html').write_text(html,encoding='utf8')
print('Report ready',H/'index.html')
