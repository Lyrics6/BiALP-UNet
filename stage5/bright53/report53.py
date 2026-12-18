"""Offline comparison, no dependencies beyond the standard library."""
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parent
res=root/'results'
def get(name):return json.loads((res/(name+'.json')).read_text(encoding='utf-8'))
s=get('combined')
p=get('selection')
v=get('verifier_selection')
gallery=get('gallery')
normal=[r['native']['standard'] for r in get('combined_photos') if r['role']=='round_holdout']
fp=[q['V']['new_fp'] for q in normal]
assert (max(fp),sum(fp),len(normal))==(6220,6608,32)
def row(mode,k):
    z=s[mode]
    t=z['DDR']['stats'][k]
    u=t['objects']['tiny_EX']
    n=z['round_holdout']['stats'][k]['native']
    cut='—' if k=='base' else (v if k=='V' else p)['cuts'][mode][k]
    return dict(mode=mode,method=k,cut=cut,dice44=z['fresh']['stats'][k]['aligned']['dice'],dice40=z['lesion_confirm']['stats'][k]['aligned']['dice'],
        dice84=t['aligned']['dice'],native_dice84=t['native']['dice'],precision=t['aligned']['precision'],recall=t['aligned']['recall'],
        EX_recall=t['aligned']['EX_recall'],SE_recall=t['aligned']['SE_recall'],tiny_touched=u['hits'],tiny_quarter=u['covered25'],
        normal_components=n['components'],normal_fraction=n['field_fpr'])
def tr(d):
    style=' class="focus"' if d['method']=='V' else ''
    cells=[d['method'],d['cut'],*[f"{d[j]:.4f}" for j in ['dice44','dice40','dice84']],d['tiny_touched'],d['tiny_quarter'],f"{d['normal_components']:.2f}",f"{100*d['normal_fraction']:.4f}%"]
    return f'<tr{style}>'+''.join(f'<td>{val}</td>' for val in cells)+'</tr>'
rows=[row(mode,k) for mode in s for k in s[mode]['DDR']['stats']]
with (res/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def table(mode):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{j}</th>' for j in ['方法','门槛','Dice 44 张','40 张','合计 84 张','触及','覆盖 ≥¼','正常图块数','误报面积'])+'</tr></thead><tbody>'+''.join(tr(d) for d in rows if d['mode']==mode)+'</tbody></table></div>'
def panel(i,e):
    title=['从零覆盖到覆盖六成','仍然漏检的微小标注','正常图上的新增误报'][i]
    gr=['原图','人工标注' if i<2 else '正常图，无位置标注','5.2 折中版','5.3 加入复核']
    imgs=''.join(f'<figure><img alt="{title}，{g}" src="gallery/{i}_{j}.png"><figcaption>{g}</figcaption></figure>' for j,g in enumerate(gr))
    return f'<article><h3>{title}</h3><small>{e["id"]}　·　{e["caption"]}</small><div class="grid">{imgs}</div></article>'
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5.3　微小亮斑补检</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#18302f;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1090px;padding:34px 20px 60px;margin:auto}a{color:#03685f}h1{font-size:clamp(26px,4vw,39px);line-height:1.23;margin:16px 0}
h2{font-size:23px;margin:34px 0 10px}h3,p{margin:8px 0}header{background:#103c3d;color:white;padding:24px 30px;border-radius:18px;margin-top:20px}
header small{color:#82e1cc}article,details,section{background:white;border:1px solid #dde6e3;margin:12px 0;padding:18px;border-radius:14px}
.grid,.numbers{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:15px}.numbers{grid-template-columns:repeat(3,1fr)}
.numbers div{background:#fff;border-radius:14px;padding:16px 20px}.numbers b{display:block;font-size:clamp(18px,2.4vw,27px);color:#01655d}
figure{margin:0}img{display:block;width:100%;border-radius:8px}figcaption{text-align:center;padding:6px 0;font-size:14px}small{color:#526669}
summary{cursor:pointer;font-weight:650}.scroll{overflow-x:auto}table{min-width:850px;width:100%;font-size:14px;text-align:right;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:8px 7px;border-bottom:1px solid #e4ebeb}th{background:#f1f5f4}.focus{background:#e1f6ee;color:#064d41;font-weight:bold}
@media(max-width:680px){.grid{grid-template-columns:repeat(2,1fr)}.numbers{grid-template-columns:1fr}.numbers div{padding:10px 15px}header{padding:20px}}
</style><main><nav><a href="../../项目总览.html">项目总览</a>　/　<a href="../filter52/index.html">5.2 区域筛选</a>　/　5.3</nav>
<header><small>第五阶段　·　03　　微小亮斑补检</small><h1>保留 5.2 的结果，只复核可能漏掉的亮点</h1>
<p>建议下一步使用带二次筛选的标准版 V。两组病灶图的平均 Dice 都有小幅提高，但大部分微小硬性渗出仍未检出。正常图的新增误报主要集中在一张照片。</p></header>
<div class="numbers"><div>84 张病灶图平均 Dice<b>0.4356 → 0.4387</b></div><div>566 块中覆盖至少四分之一<b>29 → 43 块</b></div><div>32 张正常图每张误报区域<b>23.50 → 26.31 个</b></div></div>
<h2>多找到的亮点可信度如何</h2><section>
<p>5.2 折中版先筛掉可疑碎片，同时降低有依据的小区域的保留门槛。5.3 从剩余位置再找亮点。白顶帽找局部亮起的细节，专用 U-Net 检查周围纹理，最后让小型分类网络综合颜色、视盘位置、反光、PCA 残差和已有网络分数决定是否补入。</p>
<p>只要碰到一个像素就算命中，微小硬性渗出从 45 块增至 67 块。要求覆盖至少四分之一时增加 14 块，其中 7 块此前完全没找到，另 7 块原本只覆盖了一小部分。按原图统计，仍有 499 块完全未触及。</p>
<p>合并两组后，37 张 Dice 提高，10 张降低，37 张不变。正常图中 23 张没有新增像素。新增的 6,608 个误报像素中，6,220 个来自 rfmid_test_521。不同照片分辨率不同，该比例按原始像素合计。全部 32 张仍计入统计。</p></section>
<h2>同一位置对照</h2><p>黄色为人工标注，青色为原有结果，粉色为新增预测。按补回比例、漏掉的标注面积和新增误报面积分别选取极端示例，不能代表平均效果。</p>
"""+''.join(panel(i,e) for i,e in enumerate(gallery))+"""
<h2>四个方向各自起了什么作用</h2><section>
<p><b>A 局部亮度</b> 补到一些小点，但单独使用时误报很多。<b>B 高分辨率 U-Net</b> 单独补检较保守。<b>C 视盘和反光降权</b> 与 B 搭配有帮助。<b>D 固定 PCA 规则</b> 加在 ABC 后使微小标注的四分之一覆盖数从 49 降到 35。各组合都在开发图上单独定门槛。</p>
<p>直接使用 ABC 能覆盖 49 块，但正常图误报增加到每张 41.53 个。补充实验 V 学习如何综合证据，覆盖 43 块，控制误报的效果更好。V 保留 PCA 信息，没有强制所有亮点都通过同一个 PCA 门槛。</p></section>
<details><summary>查看分组、门槛和全部组合</summary>
<p>base 为 5.2 折中版。A、B 是候选来源，C、D 只能修正候选分数。门槛以千分位表示，取严格大于。触及和覆盖按原图的 566 个微小硬性渗出标注块计，等效直径换算到长边 960 后不超过 3 像素。Dice 在对齐画布按四类并集逐图平均。正常图块数和误报面积按原图逐图平均。</p>
"""+''.join(f'<h3>{title}</h3>'+table(m) for m,title in [('standard','标准预算，推荐使用 V'),('strict','更严的误报限制'),('dice','仅按开发图 Dice 选门槛，未限制新增误报')])+"""
</details><details><summary>实验设计与局限</summary><p>299 张 DDR 训练图用于亮斑网络，80 张开发图用于定门槛与训练二次筛选器。开发图按照片四折留出，评估图使用四折平均。标准预算要求在开发图的两种坐标上，新增误报像素占非病灶面积的逐图均值都不超过 0.03%，严格预算为 0.01%。这些约束不保证新图的误报数或面积。</p>
<p>首轮 12 组固定组合均未通过标准预算下的 Dice 选型要求，首轮选择仍为 5.2。查看首轮表现后新增 V，开发图两种坐标平均 Dice 从 0.4406 提高到 0.4458。V 的宽松版整体 Dice 更高，但突破标准预算。84 张 DDR 病灶图和 32 张 RFMiD 正常图已在之前的阶段反复分析，本轮属于开发对照，不能视作独立盲测。正常图按图像级标签将所有预测计作误报。</p></details>
<p><a href="README.md">运行说明</a>　·　<a href="results/comparison.csv">分组对比 CSV</a>　·　<a href="results/verifier_photos.csv">复核版逐图数据</a>　·　<a href="verification.json">核验记录</a></p></main></html>"""
(root/'index.html').write_text(page,encoding='utf-8')
