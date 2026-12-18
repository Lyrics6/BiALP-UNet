"""Local report, populated entirely from audited measurements."""
from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent
def get(k):return json.loads((D/'results'/(k+'.json')).read_text(encoding='utf8'))
check=json.loads((D/'verification.json').read_text(encoding='utf8'))
for name,sha in check['files'].items():assert hashlib.sha256((D/'results'/name).read_bytes()).hexdigest()==sha
s=get('summary')
d,n=s['DDR'],s['round_holdout']
test=get('sensitivity')['groups']
trace=get('trace')['groups']
labels=dict(EX='硬性渗出',SE='软性渗出',HE='出血',MA='微动脉瘤')
names=dict(rim='视野边缘',disc='视盘附近',macula='黄斑附近',repair='血管填充区',vessel_only='其余血管',near='血管外侧邻带',rest='其余视野')
def pc(v):return f'{v:.1%}' if v is not None else '—'
def q(v):return f'{v:.3%}' if v is not None else '—'
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in head.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def bar(v):return f'<span class="bar" style="--w:{v*100:.1f}%">{pc(v)}</span>'
def locs(g):
    rows=[]
    for k,name in names.items():
        z=s[g]['zones'][k]
        row=[name,pc(z['area_share']),bar(z['fp_share']),q(z['fpr'])]
        if g!='round_holdout':row+=[pc(z['target_share']),bar(z['fn_share']),pc(z['fnr'])]
        else:row+=[z['fp_photos'],s[g]['predicted']['locations'][k]['n']]
        rows.append(row)
    return table('互斥分区 视野份额 误报份额 区内误报率 '+('标注份额 漏检份额 区内漏检率' if g!='round_holdout' else '有误报图数 原图误报块'),rows)
def types(g):
    rows=[]
    for k,name in labels.items():
        v=s[g]['classes'][k]
        rows.append([name,v['photos'],v['n'],v['missed'],bar(v['miss']),pc(v['low']),bar(v['macro_aligned']),v['fn_aligned']])
    return table('病灶 原图有标注张数 标注块 完全漏掉 完全漏检率 覆盖不足25% 逐图像素漏检率 漏检像素总数',rows)
def sizes():
    rows=[]
    for m,name in [('tiny','≤ 3'),('small','3 至 8'),('medium','8 至 20'),('large','> 20')]:
        def fmt(t):
            return f"{t['missed']}/{t['n']} · {pc(t['miss'])}" if t['n'] else '—'
        rows.append([name]+[fmt(d['classes'][k]['sizes'][m]) for k in labels]+[fmt(d['sizes'][m])])
    return table('等效直径 硬性渗出 软性渗出 出血 微动脉瘤 全部',rows)
def gallery():
    cards=''
    titles=['正常图 · 黄斑中心附近的误报','正常图 · 血管外侧邻带误报','大面积出血漏检','软性渗出覆盖不全','成簇微小硬性渗出','微小微动脉瘤']
    for i,r in enumerate(get('gallery')):
        cards+=f"<article><h3>{titles[i]}</h3><p>{r['id']}　原图中心坐标 ({r['xy'][0]}, {r['xy'][1]})</p><div class='grid'>"
        for j,cap in enumerate(['原图局部','全部标注' if i>=2 else '正常图无标注','4.5 ED 预测','错误分布']):
            src=f'gallery/{i}_{j}.png'
            cards+=f'<figure><a href="{src}"><img loading="lazy" src="{src}" alt="{cap}"></a><figcaption>{cap}</figcaption></figure>'
        cards+='</div></article>'
    return cards
def figures():
    v='<div class="maps">'
    for k,name in [('normal_fp','32 张正常图 · 误报'),('ddr_fp','84 张 DDR · 误报'),('ddr_fn','84 张 DDR · 漏检')]:
        v+=f'<figure><a href="gallery/{k}.png"><img src="gallery/{k}.png" alt="{name}"></a><figcaption>{name}</figcaption></figure>'
    return v+'</div>'
central=test['round_holdout']['regions']['mac15']
old=trace['round_holdout']['central']['fp']
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5.1　4.5 ED 误报和漏检复核</title>
<style>
*{{box-sizing:border-box}}body{{background:#eef4f5;color:#193640;font:16px/1.75 "Microsoft YaHei",sans-serif;margin:0}}main{{max-width:1230px;margin:auto;padding:24px}}
header,section{{padding:22px 28px;margin-bottom:20px;border-radius:17px;background:white}}header{{background:#112f40;color:white}}header b{{color:#80f3d9}}h1,h2,p,h3{{margin:8px 0 12px}}h1{{font-size:29px}}h2{{font-size:22px}}h3{{font-size:17px}}
a{{color:#05695d}}header a{{color:#9eebdc}}.scroll{{overflow:auto}}table{{border-collapse:collapse;white-space:nowrap;font-size:14px;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:8px 10px;text-align:right;border-bottom:1px solid #e3eaeb}}th{{color:#065c56;background:#e8f4f2}}th:first-child,td:first-child{{text-align:left}}.bar{{display:inline-block;min-width:78px;width:100%;padding-right:4px;background:linear-gradient(90deg,#b6ece0 var(--w),transparent var(--w))}}.grid,.maps{{display:grid;gap:9px;grid-template-columns:repeat(4,1fr)}}.maps{{grid-template-columns:repeat(3,1fr)}}figure{{margin:0}}img{{display:block;width:100%;border-radius:6px}}figcaption{{text-align:center;font-size:14px}}article{{margin:24px 0}}article p,small{{font-size:14px;color:#49616c}}summary{{cursor:pointer;color:#00675b;font-weight:bold;margin:12px 0}}details{{margin:12px 0}}@media(max-width:700px){{main,section,header{{padding:10px}}.grid{{grid-template-columns:1fr 1fr}}.maps{{grid-template-columns:1fr}}}}@media print{{article,table{{break-inside:avoid}}}}
</style><main><header>数字图像处理　/　拓展任务　/　5.1　固定 4.5 ED
<h1>误报集中在哪里，哪些标注最容易漏？</h1>
<p>正常图最集中的误报热点在<b>黄斑中心</b>。按完整标注块计算，<b>硬性渗出</b>漏得最多。按每张图漏掉的面积比例计算，<b>软性渗出</b>最高。按所有漏检像素的总量计算，<b>出血</b>占比最大。</p>
<a href="#where">空间分布</a>　<a href="#what">四类病灶</a>　<a href="#size">病灶大小</a>　<a href="#image">局部原图</a>　<a href="#files">复核数据</a></header>
<section id="where"><h2>01　把不同眼底对齐后叠加错误位置</h2>
{figures()}<p>左圈 M 为黄斑，右圈 OD 为视盘。越亮表示附近单位可见面积累积的错误越多。每幅图独立调色，只能在同一幅图内比较位置。漏检图同时受真实病灶分布影响。</p>
<h3>32 张 RFMiD 正常图</h3>
<p>黄斑中心半径 15 像素只占 {q(central['area_share'])} 的有效视野，却聚集了 {pc(central['fp_share'])} 的误报面积，涉及 {central['fp_photos']} 张图。扩大至 45 像素后占全部误报的 {pc(n['zones']['macula']['fp_share'])}。这个热点在原图复核中仍然存在，按原图合并像素，45 像素对应区的份额为 {pc(n['native']['macula']['fp_share'])}。</p>
{locs('round_holdout')}
<p>在最中心的 {sum(old.values())} 个误报像素中，{old['E']+old['both']} 个也被原 4.3 整图分支标为阳性。这个重合提示需要检查整图分支对黄斑中心的响应，尚不能定位到某个模型的因果作用。原图共 865 个独立误报区域，血管外侧邻带有 343 个，黄斑附近有 86 个。</p>
<h3>84 张 DDR 病灶图</h3>{locs('DDR')}
<p>位置先按边缘、视盘、黄斑、填充区、血管、外侧 3 像素邻带、其余视野划分，互不重复。误报和漏检份额分别以全图误报、漏检像素为分母。区内误报率以该区未标注面积为分母，区内漏检率以该区标注面积为分母。</p>
<p>把填充区独立拿出来看，含与其他区域重合的部分，{d['zones']['all_repair']['gt']} 个标注像素中漏了 {d['zones']['all_repair']['fn']} 个，占 {pc(d['zones']['all_repair']['fnr'])}，但只贡献全部漏检的 {pc(d['zones']['all_repair']['fn_share'])}。视盘附近仅 {d['zones']['all_disc']['gt_photos']} 张图有标注，区内比率要谨慎解释。</p>
<details><summary>按 44 张和 40 张分开查看</summary><h3>44 张</h3>{locs('fresh')}<h3>40 张</h3>{locs('lesion_confirm')}</details>
<h3>排查大面积出血对结果的影响</h3>
<p>按平滑后的绿色通道分组，亮度最低约一成的区域占了 {pc(d['zones']['dim']['fn_share'])} 的漏检。出血本身会影响亮度，无法仅凭此确定归一化是否有误。</p>
<p>DDR_007-7176-400 和 DDR_007-7236-400 两图贡献了 {pc(1-test['without2']['he_fn']/test['DDR']['he_fn'])} 的出血漏检像素。仅作敏感性检查，排除这两张后，出血占全部漏检的份额从 {pc(test['DDR']['he_share'])} 变为 {pc(test['without2']['he_share'])}。距视野边缘 36 像素内的漏检份额从 {pc(test['DDR']['regions']['edge36']['fn_share'])} 变为 {pc(test['without2']['regions']['edge36']['fn_share'])}。主表保留两张。</p></section>
<section id="what"><h2>02　84 张图都有命中，仍有 {d['objects']['missed']:,} 个标注块完全漏掉</h2>
{types('DDR')}
<p>前五项在原图按各类八连通标注计算。完全漏掉指预测与该块没有一个像素重合，覆盖不足四分之一包含完全漏掉的块。后两项在统一画布上计算。逐图像素漏检率先按图计算再平均，只纳入含该类标注的图。像素总数让大面积病灶权重更高，类别重叠时分别计入。</p>
<p>四类共 {d['objects']['n']:,} 个标注块。相邻病灶可能连在一起，区域数量不能解释为独立病灶个数。ED 预测的是四类并集，表中仅检验有没有覆盖各类标注。</p>
<details><summary>分组复核病灶类型</summary><h3>44 张</h3>{types('fresh')}<h3>40 张</h3>{types('lesion_confirm')}</details></section>
<section id="size"><h2>03　哪些大小最容易漏掉</h2>{sizes()}
<p>表格显示完全漏掉的块数 / 标注块数与百分比。按等效圆直径折算到长边 960，区间含上限。最小一档硬性渗出在两组分别漏了 197/218、324/348。最小一档软性渗出仅 4 块，样本很少。</p>
<p>84 张图的 {d['components'] if 'components' in d else d['predicted']['all']['n']} 个预测区域中，{d['predicted']['all']['missed']} 个与任何标注都不重叠。按图平均，完整错报区域占误报面积的 {pc(d['fp_whole_share'])}，剩余部分在有命中的预测区域中。全部漏掉的标注并集区域占原图漏检面积的 {pc(d['fn_whole_share'])}，剩余是已命中区域没覆盖完整的部分。两类错误需要分别处理。</p></section>
<section id="image"><h2>04　回到同一张原图复核</h2><p>第四列中，黄色是漏掉的标注，粉色是误报，青色是预测与标注的交集。局部展示大面积错误或成簇漏检，特意选取困难样本，不能代表平均表现。</p>{gallery()}</section>
<section id="files"><h2>05　接下来优先验证什么</h2>
<p>先检查黄斑中心附近的误报与血管旁细碎误报，用真实标注监测筛选时是否伤及原有命中。微小硬性渗出和大面积出血需要分别考虑补检和范围恢复，单靠删除预测区域解决不了漏检。</p>
<p>本轮没有修改 4.5 ED，也没有运行 5.2。使用历次已见过的评估图，未加入开发图。正常图按全视野阴性评价，DDR 误报指没有四类标注支持的预测。解剖位置使用预测中心和血管掩膜，不能根据相关性直接归因。</p>
<a href="README.md">口径与复现</a>　<a href="results/class_summary.csv">类型与尺寸</a>　<a href="results/zone_summary.csv">区域汇总</a>　<a href="results/zones.csv">逐图分区</a>　<a href="results/lesions.csv">逐块标注</a>　<a href="results/predictions.csv">逐块预测</a>　<a href="results/sensitivity.json">敏感性</a>　<a href="results/trace.json">分支重合</a>　<a href="verification.json">核验</a>　<a href="../../项目总览.html">项目总览</a></section></main></html>"""
(D/'index.html').write_text(html,encoding='utf-8')
