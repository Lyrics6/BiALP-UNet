from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
res=root/'results'
def get(k):return json.loads((res/(k+'.json')).read_text(encoding='utf-8'))
s=get('summary')
u=get('limit_summary')
s['DDR']['limit']=u['DDR']
s['round_holdout']['limit']=u['round_holdout']
labels={'AC':'AC 主版本','BC':'BC 对照','C':'C 对照','bright':'AC + 亮斑生长','limit':'AC + 限制生长面积','flat_bright':'只放宽亮斑门槛','open':'AC + 微小亮点生长','assistC':'微小亮点由 C 确认','assistBC':'微小亮点由 BC 确认','both':'微小亮点由两者确认','edge':'原分割边缘生长','open+edge+bright':'三路全部合并','AC_seed':'全部 AC 作为种子','BC_seed':'BC 独立生长','C_seed':'C 独立生长','both+bright':'双重确认 + 亮斑生长'}
def records(keys):
    for k in keys:
        x=s['DDR'][k];nn=s['round_holdout'][k]['native']
        yield dict(method=k,title=labels.get(k,k),dice=x['aligned']['dice'],boundary=x['aligned']['boundary_F1'],hits=x['tiny']['hits'],
             quarter=x['tiny']['quarter'],normal_fraction=nn['field_fpr'],normal_count=nn['components'],added_fp=nn['added_fp'])
def table(keys):
    header=['方法','Dice','边界 F1','命中','覆盖 ≥¼','误报面积','误报块数']
    rows=''
    for q in records(keys):
        v=[q['title'],f"{q['dice']:.5f}",f"{q['boundary']:.5f}",q['hits'],q['quarter'],f"{q['normal_fraction']:.4%}",f"{q['normal_count']:.2f}"]
        rows+=('<tr class="main">' if q['method']=='limit' else '<tr>')+''.join(f'<td>{a}</td>' for a in v)+'</tr>'
    return '<div class="scroll"><table><tr>'+''.join('<th>'+k+'</th>' for k in header)+'</tr>'+rows+'</table></div>'
def gallery():
    for i,p in enumerate(get('gallery')):
        names=['原图','人工标注' if i<2 else '正常图，无位置标注','AC','亮斑生长','限制生长面积']
        title=['补全了标注边缘','扩张到了标注之外','正常图上的误报'][i]
        text=f"整图 Dice 从 {p['old']:.4f} 变为 {p['new']:.4f}" if i<2 else f"整图新增误报像素由 {p['extra']:,} 降至 {p['limited']:,}"
        images=''.join(f'<figure><a href="gallery/{i}_{j}.png"><img src="gallery/{i}_{j}.png" alt="{n}"></a><figcaption>{n}</figcaption></figure>' for j,n in enumerate(names))
        yield f"<section><h3>{title}</h3><p>{p['id']}　·　{text}</p><div class='gallery'>{images}</div></section>"
allrows=list(records(s['DDR']))
with (res/'all_methods.csv').open('w',newline='',encoding='utf-8-sig') as file:
    w=csv.DictWriter(file,fieldnames=list(allrows[0]))
    w.writeheader();w.writerows(allrows)
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5.4 双阈值区域生长</title><style>
*{box-sizing:border-box}body{background:#f0f4f3;color:#133b3b;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif;margin:0}
main{max-width:1080px;margin:auto;padding:26px 16px 54px}a{color:#00645b}header{padding:23px 28px;background:#103a3c;color:white;border-radius:14px;margin:18px 0}
header small{color:#a4e3d3}h1{font-size:clamp(24px,3vw,34px);line-height:1.35}h2{font-size:22px;margin:26px 0 10px}p,h3{margin:9px 0}
section,details{background:white;border:1px solid #dae5e1;border-radius:14px;padding:16px 20px;margin:12px 0}
summary{cursor:pointer;font-weight:700}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;min-width:740px;text-align:right;font-variant-numeric:tabular-nums;font-size:14px}
td,th{padding:9px;border-bottom:1px solid #e1eae7}td:first-child,th:first-child{text-align:left}th{background:#f1f5f3}.main{background:#dbf5eb;font-weight:bold;color:#075547}
.gallery{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}figure{margin:0;text-align:center;font-size:14px}img{width:100%;border-radius:6px}
.note{font-size:14px;color:#516664}@media(max-width:720px){.gallery{grid-template-columns:repeat(2,1fr)}}
</style><main><nav><a href="../../项目总览.html">项目总览</a>　/　<a href="../tiny531/index.html">5.3.1 微小亮斑补检</a>　/　5.4</nav>
<header><small>第五阶段　·　双阈值区域生长</small><h1>保留 AC 的 304 个微小命中，改善已有区域的边界</h1>
<p>建议下一轮以 AC 加面积限制的亮斑生长为候选。84 张病灶图上，平均 Dice 从 0.43545 提高到 0.43961。微小标注中达到四分之一覆盖的从 249 块增到 250 块。未新增完全漏掉的微小标注命中。</p></header>
<h2>先看主版本和对照</h2><section>"""+table(['AC','bright','limit','C','BC','C_seed','BC_seed'])+"""
<p>AC 的像素全部保留。亮斑生长以 AC 中原有的 5.3 掩膜为种子，沿八邻域吸收分数超过 904 的弱候选。5.3 亮斑补检的原门槛是 947。单独由 AC 放宽门槛补入的小点继续保留，首轮预选方案不让它们单独触发生长。</p>
<p>限制版把新增面积控制在原图有效视野的约 0.0818% 内。超过上限时，低门槛先提高到 930，仍超限就保留 AC。两张图触发收紧，其中一张正常图、一张病灶图。此方案在首轮复核后提出，上限从 80 张开发图确定。</p>
<p class="note">命中按 566 个微小硬性渗出标注块统计，重合一个像素即计入。覆盖 ≥¼ 要求至少覆盖标注块的四分之一。Dice 和边界 F1 为对齐画布逐图均值，边界允许一个像素的八邻域偏差。误报采用 32 张正常图的原图连通块及视野占比均值。</p></section>
<h2>误报区域变少，面积却增加了</h2><section>
<p>首轮亮斑生长让 6 张正常图上的相邻误报发生合并，合计少了 75 个连通区域。全程没有删除原有像素。与 AC 相比，首轮在正常图新增 10,857 个误报像素，限制版新增 4,528 个。限制版把新增量减少约 58%，误报面积仍高于原 AC。</p>
<p>限制版在两组病灶图的 Dice 分别为 0.43897 和 0.44031。相对 AC，35 张提高、15 张下降、34 张不变。按图配对的 Dice 增量 95% 自助法区间约为 +0.00145 至 +0.00754。此前已在相同照片上分析错误，这次比较不能代表独立盲测效果。</p></section>
<h2>检查生长方向</h2><p>黄色为人工标注，青色为 AC 原有预测，粉色为生长新增。选取 Dice 改善最大、退步最大和正常图新增误报最多的例子。点击图片可放大。</p>
"""+''.join(gallery())+"""
<details><summary>三条生长路线与 C、BC 的作用</summary>"""+table(['AC','edge','open','assistC','assistBC','both','bright','flat_bright','both+bright','open+edge+bright','AC_seed'])+"""
<p>只放宽亮斑门槛在复核图上得到略高的 Dice，但正常图上出现更多独立误报。微小亮点生长能增加达到四分之一覆盖的标注数量，三路全开则增加了更多误报面积。C 和 BC 对起点的限制收益很小。</p></details>
<details><summary>全部配置明细</summary>"""+table(s['DDR'])+"""</details>
<p><a href="README.md">运行说明与方法名</a>　·　<a href="results/all_methods.csv">全部配置</a>　·　<a href="results/limit_photos.csv">限制版逐图表</a>　·　<a href="verification.json">首轮核验</a>　·　<a href="limit_verification.json">限制版核验</a></p></main></html>"""
(root/'index.html').write_text(page,encoding='utf-8')
