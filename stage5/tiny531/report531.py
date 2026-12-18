"""Build a standalone local report with a compact default view and optional detail."""
from pathlib import Path
import json
d=Path(__file__).resolve().parent
def get(k):return json.loads((d/'results'/(k+'.json')).read_text(encoding='utf-8'))
summary=get('summary')
selection=get('selection')
effects=get('effects')
gallery=get('gallery')
assert selection['primary']=='C' and summary['standard']['C']['hits']==181
names=dict(base='5.3 基准',flat='统一降门槛',A='动态阈值',B='群聚',C='专用网络',D='局部 PCA',AC='动态阈值 + 网络',BC='群聚 + 网络',ABCD='四项全开')
def table(mode,keys):
    head=['方案','命中 / 566','覆盖 ≥¼','44 张 Dice','40 张 Dice','总 Dice','正常图块数','误报面积']
    rows=''
    for k in keys:
        a=summary[mode][k]
        data=[(k+' ' if k not in ('base','flat') else '')+names.get(k,''),a['hits'],a['covered25'],*[f"{a[m]:.4f}" for m in ['fresh_dice','lesion_confirm_dice','dice']],f"{a['normal_regions']:.2f}",f"{a['normal_fraction']:.4%}"]
        rows+=('<tr class="chosen">' if k=='C' and mode=='standard' else '<tr>')+''.join(f'<td>{v}</td>' for v in data)+'</tr>'
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{v}</th>' for v in head)+'</tr></thead><tbody>'+rows+'</tbody></table></div>'
def examples():
    labels=['原始照片','人工标注','5.3 基准','C 专用网络','BC 群聚 + 网络','AC 动态阈值 + 网络','ABCD 四项全开']
    titles=['专用网络补到了原先漏掉的微小亮点','群聚让邻近的小点获得支持','动态阈值帮助保留极小区域','单项仍然漏检，四项合用仅覆盖一小部分','正常图上的误报集中区域']
    panels=''
    for i,q in enumerate(gallery):
        bits=''
        for j,name in enumerate(labels):
            if i==4 and j==1:name='正常图，无位置标注'
            path=f'gallery/{i}_{j}.png'
            bits+=f'<figure><a href="{path}"><img alt="{name}" src="{path}"></a><figcaption>{name}</figcaption></figure>'
        panels+=f'<article id="p{i}"'+(' hidden' if i else '')+f'><h3>{titles[i]}</h3><div class="images">{bits}</div><p>{q["id"]}　·　{q["caption"]}</p></article>'
    return panels
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5.3.1｜微小硬性渗出补检</title><style>
*{box-sizing:border-box}body{background:#f0f4f3;color:#153837;font:16px/1.65 system-ui,'Microsoft YaHei',sans-serif;margin:0}
main{max-width:1180px;margin:auto;padding:28px 18px 60px}a{color:#006961}
header{background:#10393b;border-radius:16px;padding:24px 28px;color:white;margin:16px 0}small{color:#9de2d5;letter-spacing:.05em}
h1{font-size:clamp(25px,3vw,35px);line-height:1.3}h2{font-size:22px;margin:28px 0 10px}p,h3{margin:10px 0}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.metrics div,section,details{border-radius:14px;background:white;padding:16px 18px;border:1px solid #dae5e0}
.metrics b{display:block;color:#006359;font-size:26px}details{margin:12px 0}summary{cursor:pointer;font-weight:bold}
.scroll{overflow:auto}table{border-collapse:collapse;min-width:890px;width:100%;font-size:14px;font-variant-numeric:tabular-nums;text-align:right}
td,th{padding:9px;border-bottom:1px solid #e1eae7}td:first-child,th:first-child{text-align:left}th{background:#f1f5f3}.chosen{background:#dbf5eb;color:#005a50;font-weight:700}
.note,article p{color:#496863;font-size:14px}button{font:inherit;border:1px solid #a4bab4;border-radius:8px;background:white;color:#135851;padding:6px 13px;margin:4px;cursor:pointer}
button[aria-pressed=true]{background:#006659;color:white}.images{display:grid;grid-template-columns:repeat(7,1fr);gap:6px}figure{margin:0;text-align:center;font-size:13px}
img{width:100%;border-radius:6px}article h3{font-size:17px}
@media(max-width:860px){.images{grid-template-columns:repeat(3,1fr)}.metrics{grid-template-columns:1fr}.metrics b{font-size:22px}}
</style><main><nav><a href="../../项目总览.html">项目总览</a>　/　<a href="../bright53/index.html">5.3 亮斑补检</a>　/　5.3.1</nav>
<header><small>第五阶段　·　微小硬性渗出</small><h1>专用网络找回了 114 个漏检标注块</h1><p>建议后续以 C 标准版为基准。它保留了 5.3 的全部预测。在原先漏掉的 499 块中，有 114 块被触及，其中 77 块覆盖了至少四分之一的面积。仍有 385 块完全漏检。</p></header>
<div class="metrics"><div>微小标注命中率<b>11.8% → 32.0%</b>67 → 181 块，共 566 块</div><div>覆盖至少四分之一的标注<b>43 → 144 块</b>84 张图的平均 Dice 从 0.4387 到 0.4406</div><div>正常图每张误报区域<b>26.31 → 31.22 个</b>误报面积从 0.1470% 到 0.1521%</div></div>
<h2>四个方向分别带来了什么</h2><section>"""+table('standard',['base','flat','A','B','C','D','BC','AC','ABCD'])+"""
<p class="note">触及一个标注像素即为命中。覆盖 ≥¼ 要求重合面积至少占标注块的 25%。标注块按原图连通区域统计，等效直径折算到长边 960 后不超过 3 像素。Dice 为四类病灶并集在对齐画布上逐图平均，正常图按有效视野内的原图结果逐图平均。</p>
<p><b>看单项</b>　C 命中数最多，A 次之。B 的整体 Dice 最高。D 对亮点有帮助，但在四个单项中增加的误报区域最多。</p>
<p><b>看组合</b>　BC 的整体 Dice 和命中数都高于 C，但正常图平均多 3.19 个误报区域。AC 命中最多，代价是 84 张图中 50 张的 Dice 下降。四项全开增加的误报区域最多。</p>
<p><b>为什么仍选 C</b>　80 张开发图上，BC 和 AC 的平均 Dice 均稍低于基准，没有通过预设规则。C 是开发图提前选定的方案。BC 保留作下一轮对照。</p></section>
<h2>原图对照</h2><section><p>黄色为人工标注，青色为 5.3 已有结果，粉色为新增预测。点击图像放大。</p>
<div id="buttons">"""+''.join(f'<button aria-pressed="{str(i==0).lower()}" onclick="show({i})">{t}</button>' for i,t in enumerate(['补回','群聚','极小亮点','漏检','正常图误报']))+'</div>'+examples()+"""
<p class="note">前三个例子按指定方案补回的覆盖率选择，另展示仍有漏检的较大微小标注和 C 新增误报像素最多的正常图。示例不代表平均效果。</p></section>
<h2>结果能说明多少</h2>
<section><p>即使排除微小标注最集中的 7019 号图，C 在剩余 410 块上的命中数也从 63 提高到 154。两组 DDR 图都出现改善。C 新增的原图像素都来自 5.3 已有正分数的位置，完全没有候选的盲区仍待解决。</p>
<p>C 的平均 Dice 增加 0.00187，按照片配对的 95% 自助法区间约为 −0.00133 至 +0.00552。38 张提高，34 张降低，12 张不变。整体分割收益尚不确定。正常图新增的 7,760 个误报像素中，6,206 个来自 rfmid_test_521，全部样本均计入。</p>
<p>本轮使用 299 张 DDR 训练图和 80 张开发图。44 张及 40 张病灶图、32 张正常图均未用于本轮拟合或定门槛。前期错误分析已使用这些图片，结果属于项目内的重复比较，不能当作独立盲测。</p></section>
<details><summary>全部 15 组组合、基准与统一降门槛对照</summary><p>每组分别在开发图定门槛。标准组两种坐标的平均新增误报像素占非病灶面积的比例均不超过 0.03%，严格组上限为 0.01%。</p>
<h3>标准组</h3>"""+table('standard',summary['standard'])+'<h3>严格组</h3>'+table('strict',summary['strict'])+"""
</details><details><summary>加入某个方向后，平均能多找回多少标注</summary><p>保持其余开关相同，逐对比较加入该项前后的结果，空组合对应统一降门槛。每项共 8 对，各组在同一误报预算下重新定门槛。以下是平均变化，不能相加预测融合结果。</p>"""+''.join(f'<p><b>{letter} {names[letter]}</b>　命中 {q["hits"]:+.1f} 块，覆盖 ≥¼ {q["covered25"]:+.1f} 块，Dice {q["dice"]:+.5f}，每张正常图误报 {q["normal_regions"]:+.2f} 个。</p>' for letter,q in effects['standard'].items())+"""</details>
<p><a href="README.md">运行及设计说明</a>　·　<a href="results/comparison.csv">分组表</a>　·　<a href="results/pairs.csv">逐对贡献</a>　·　<a href="results/lesions.csv">逐标注块</a>　·　<a href="verification.json">核验记录</a></p>
</main><script>function show(i){document.querySelectorAll('article').forEach((a,k)=>a.hidden=k!==i);document.querySelectorAll('button').forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)))}</script></html>"""
(d/'index.html').write_text(page,encoding='utf-8')
