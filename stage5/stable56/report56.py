from pathlib import Path
import json,csv
root=Path(__file__).resolve().parent
lab=root.parent/'fusion55'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
s=read(lab/'results/summary.json')
stable=read(root/'stable.json')
checks=read(root/'verification.json')
gallery=read(root/'gallery.json')
assert stable['main']=='balanced_ML' and checks['mask_count']==232
names={'base':'5.4 基准','H':'出血补检','M':'微动脉瘤补检','L':'亮斑边界','HM':'出血 + 微动脉瘤','HL':'出血 + 亮斑边界','ML':'5.6 稳定版','HML':'三路全开'}
def table(arms,mode='balanced'):
    data=''
    for arm in arms.split():
        k=mode+'_'+arm if arm!='base' else arm
        a=s['DDR'][k]['aligned'];n=s['round_holdout'][k]['native'];t=s['DDR'][k]['objects']
        label=names[arm] if mode=='balanced' or arm=='base' else arm
        vals=[label,f"{a['dice']:.5f}",f"{a['boundary_F1']:.5f}",t['all']['hits'],t['all']['quarter'],f"{n['field_fpr']:.4%}",f"{n['components']:.2f}"]
        data+=('<tr class="main">' if k==stable['main'] else '<tr>')+''.join(f'<td>{v}</td>' for v in vals)+'</tr>'
    titles=['实验','Dice','边界 F1','命中块数','覆盖 ≥¼','正常图误报面积','每张误报块数']
    return '<div class="scroll"><table><tr>'+''.join('<th>'+v+'</th>' for v in titles)+'</tr>'+data+'</table></div>'
def gallery_html():
    items=''
    labels=['微动脉瘤补回','出血标注重合','亮斑边界扩展','正常图误报','仍未发现的大块出血标注']
    for i,r in enumerate(gallery):
        cols=['原图','人工标注' if i!=3 else '正常图，无位置标注','5.4 基准','5.6 稳定版']
        tiles=''.join(f'<figure><a href="gallery/{i}_{j}.png"><img src="gallery/{i}_{j}.png" alt="{label}"></a><figcaption>{label}</figcaption></figure>' for j,label in enumerate(cols))
        items+=f'<article><h3>{labels[i]}</h3><p class="note">{r["id"]}　·　{r["note"]}</p><div class="examples">{tiles}</div></article>'
    return items
style="""<style>*{box-sizing:border-box}body{background:#f2f6f5;color:#173735;font:16px/1.68 system-ui,"Microsoft YaHei",sans-serif;margin:0}
main{max-width:1110px;padding:24px 18px 60px;margin:auto}a{color:#00655b}h1{font-size:clamp(23px,3vw,35px);line-height:1.32;margin:14px 0}h2{font-size:22px;margin:30px 0 10px}
header{background:#0b3b3c;color:white;border-radius:16px;padding:24px 28px;margin:18px 0 12px}header small{color:#a2e6db}
p,h3{margin:9px 0}.numbers,.examples{display:grid;gap:10px;grid-template-columns:repeat(3,1fr)}.examples{grid-template-columns:repeat(4,1fr)}
.numbers div,details,section,article{background:white;border:1px solid #dbe4e1;border-radius:13px;padding:16px 18px}
article,details,section{margin:12px 0}.numbers b{display:block;font-size:25px;color:#005f56}.note{color:#506b67;font-size:14px}
summary{font-weight:bold;cursor:pointer}table{border-collapse:collapse;font-size:14px;width:100%;min-width:820px;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:9px;border-bottom:1px solid #e3ebe9}td:first-child,th:first-child{text-align:left}th{background:#f2f6f5}
.scroll{overflow:auto}.main{background:#d6f6e9;color:#004e42;font-weight:700}figure{margin:0;text-align:center;font-size:14px}img{display:block;width:100%;margin:5px 0;border-radius:6px}
@media(max-width:780px){.numbers{grid-template-columns:1fr}.examples{grid-template-columns:repeat(2,1fr)}} </style>"""
def page(title,body):
    return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title>'+style+'<main>'+body+'</main></html>'
body="""<nav><a href="../../项目总览.html">项目总览</a>　/　<a href="../fusion55/index.html">5.5 三路实验</a>　/　5.6 稳定版</nav>
<header><small>眼底图像处理课程项目　·　2026 年 12 月 14 日</small>
<h1>5.6 稳定版　微动脉瘤补检与亮斑边界优化</h1>
<p>在 5.4 的 AC 限制生长版上增加两路预测。保留原有像素，48 张照片上共补回 127 个此前完全漏掉的标注块。独立出血分支仅用于对照。</p></header>
<div class="numbers"><div>84 张病灶图平均 Dice<b>0.43961 → 0.44599</b>48 张提高，32 张下降，4 张不变</div>
<div>3,410 个标注块中完全漏检<b>1,365 → 1,238</b>覆盖至少四分之一的从 1,781 增至 1,887</div>
<div>32 张正常图平均误报面积<b>0.1570% → 0.1677%</b>平均每张误报区域从 35.81 增至 37.81</div></div>
<h2>保留了什么，舍弃了什么</h2><section>"""+table('base H M L ML HML')+"""
<p><b>微动脉瘤补检</b>　对原始分辨率局部暗点补检，新增命中 101 个微动脉瘤和 26 个出血标注块。模型输出四类病灶并集，命中只表示位置重合，不代表分对了病种。</p>
<p><b>亮斑边界</b>　只从已有亮色区域向外扩展。已找到的硬性和软性渗出分别多覆盖 2,332 和 13,196 个标注像素。566 个微小硬性渗出块中，保留 304 个命中。</p>
<p><b>出血补检</b>　单独启用只新增命中 2 块，正常图误报面积升至 0.2109%。不把该分数加入正式输出。出血和亮斑共用同一网络，保留其亮斑和边界通道。</p>
<p class="note">命中以至少重合一个原图像素计。边界 F1 在统一画布使用一像素八邻域容差。正常图按整张阴性计算，区域为八连通块。各类标注可能相互重叠。</p></section>
<h2>结果如何复核</h2><section>
<p>开发集优先顺序中的前两组均超出正常图误报限制，下一组是单独亮斑边界。微动脉瘤加亮斑边界也通过复核，结合本项目减少漏检的目标，最终选用此组合。两版都保留。</p>
<p>44 张组的 Dice 从 0.43897 到 0.44108，40 张组从 0.44031 到 0.45139。84 张按图配对的 Dice 增量为 0.00638，95% 自助法区间约为 0.00329 至 0.00971。召回率由 50.31% 增至 51.63%，精确率由 50.09% 降至 49.60%。</p>
<p>5.6 使用 299 张 DDR 训练图和 80 张开发图。84 张病灶图及 32 张正常图曾用于错误分析和版本取舍。这里的稳定版指配置和权重已固定、代码可复跑，成绩属于内部复核，不是独立外部盲测。</p>
<p>在一张同时触发两路补检的图上，单图运行的 18 个掩膜与批量计算逐像素一致。116 张照片的 232 个原图及对齐掩膜均已导出并回读。额外演示图 081 没有新增像素，不计入评分。</p>
<p><a href="README.md">单图运行说明</a>　·　<a href="example081/stable_overlay.png">081 演示</a>　·　<a href="smoke/changes.png">新增像素示例</a>　·　<a href="masks/native/">原图掩膜</a>　·　<a href="verification.json">核验记录</a></p></section>
<h2>看图核对</h2><p>黄色为人工标注，青色为原有结果，粉色为暗点补检，淡紫为亮斑边界新增。按各类变化最大的局部选取例子，同时展示新误报和最大漏检。点击图片可放大。</p>"""+gallery_html()+"""
<section><h3>主要局限仍是大面积出血</h3><p>原先完全漏掉的出血标注共有 420,636 个像素，稳定版只补入其中 603 个。上图这一个靠近视野边缘的标注就占 206,700 个像素，仍未检出。虽然补回了不少小块，大块出血仍需单独研究。</p></section>
<p><a href="per_image.csv">逐图表</a>　·　<a href="per_lesion.csv">逐标注块</a>　·　<a href="stable.json">冻结参数</a>　·　<a href="review.json">复核记录</a>　·　<a href="../fusion55/results/comparison.csv">全部组合</a></p>"""
(root/'index.html').write_text(page('5.6 眼底病灶识别稳定版',body),encoding='utf-8')
body="""<nav><a href="../../项目总览.html">项目总览</a>　/　<a href="../grow54/index.html">5.4 区域生长</a>　/　<a href="../stable56/index.html">5.6 稳定版</a></nav>
<header><small>第五阶段　·　05</small><h1>三条路线各自能补回什么</h1><p>H 为出血，M 为微动脉瘤，L 为亮斑边界。通过开关对比同一份 5.4 结果上的全部七种非空组合。所有方案只增加像素。</p></header>
<section><h3>平衡档</h3>"""+table('base H M L HM HL ML HML')+"""
<p>亮斑边界带来最大的单项 Dice 提升。加入微动脉瘤补检后多触及 127 个标注块。再加入出血分支仅多触及 1 块，平均误报面积从 0.1677% 升到 0.2215%。</p></section>
<details><summary>严格档</summary>"""+table('base H M L HM HL ML HML','strict')+"""</details>
<details><summary>扩大召回档，仅作对照</summary>"""+table('base H M L HM HL ML HML','recall')+"""</details>
<section><p>原图按四类标注八连通区域计数，触及一个像素算命中。覆盖 ≥¼ 要求至少 25% 面积重合。Dice 和边界 F1 为 84 张图的对齐画布均值。正常图误报使用 32 张正常图的原图坐标。</p>
<p>开发图上的首选组合 HL 在正常图误报面积检查中未通过。原规则通过顺序中 L 在 ML 之前。经项目取舍，5.6 选择 ML，保留 L 对照。这批图已经用于方法选择，不是盲测。</p></section>
<p><a href="results/development.csv">开发集门槛</a>　·　<a href="results/comparison.csv">全部结果</a>　·　<a href="results/contrasts.csv">开关贡献</a>　·　<a href="results/lesions.csv">逐块结果</a>　·　<a href="../stable56/index.html">稳定版及失败案例</a></p>"""
(lab/'index.html').write_text(page('5.5 三路融合',body),encoding='utf-8')
