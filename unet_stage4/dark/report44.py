"""Offline Chinese review of the four methods, paired results and native crops."""
import json
from pathlib import Path
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/'results'/(name+'.json')).read_text(encoding='utf-8'))
cfg=read('selection')
s=read('summary')
tiny=read('micro')
regions=read('regions')['summary']
key=cfg['primary']
label=dict(base='4.3 基准',ring='直接补暗点',net='局部网络',screen='暗点限定范围＋网络',soft='暗点加权＋网络')
modes=dict(tight='严格',matched='主比较',wide='宽松',dice='开发集 Dice 最优')
def pc(x):return f'{x:.2%}'
def table(header,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in header.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{cell}</td>' for cell in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def stats(role,k=key,m='matched'):return s[m][role]['stats'][k]
def norm(k,m='matched'):return stats('round_holdout',k,m)['field_fpr']
def field(role):
    rows=[]
    for k in label:
        v=stats(role,k)
        cut=cfg['cuts']['matched'].get(k,'—')
        rows.append([label[k],cut,f"{v['dice']:.4f}",pc(v['recall']),pc(v['precision']),pc(v['MA_recall']),pc(v['HE_recall']),pc(v['vessel_recall']),v['misses'],f"{norm(k):.3%}"])
    return table('方法 补检阈值 Dice 召回 精确率 微动脉瘤召回 出血召回 血管内召回 完全漏检 正常图误报面积',rows)
def interval(role):
    d=s['matched'][role]['paired'][key]['dice']
    return f"逐图对比有 {d['higher']} 张 Dice 升高，{d['lower_count']} 张下降，{d['ties']} 张不变。平均变化 {d['difference']:+.4f}，按照片抽样的 95% 区间为 {d['lower']:+.4f} 至 {d['upper']:+.4f}。"
def micro():
    rows=[['4.3 基准',0,0,0,0,'0%','0 / 65']]
    for k in list(label)[1:]:
        t=tiny['both']['matched'][k]
        rows.append([label[k],tiny['fresh']['matched'][k]['any_hit'],tiny['lesion_confirm']['matched'][k]['any_hit'],t['any_hit'],t['covered25'],pc(t['pixels']/tiny['both']['pixels']),f"{t['photos']} / 65"])
    return table('方法 44张中触及/494 40张中触及/360 触及/854 覆盖≥25%/854 微小像素召回 有触及的图',rows)
def tradeoff():
    rows=[]
    for m,title in modes.items():
        t=tiny['both'][m][key]
        rows.append([title,cfg['cuts'][m][key],f"{stats('fresh',key,m)['dice']:.4f}",f"{stats('lesion_confirm',key,m)['dice']:.4f}",t['any_hit'],t['covered25'],f"{norm(key,m):.3%}"])
    return table('阈值档位 补检阈值 44张Dice 40张Dice 触及/854 覆盖≥25%/854 正常图误报面积',rows)
def native():
    rows=[]
    for role,title in [('fresh','44 张'),('lesion_confirm','40 张'),('round_holdout','32 张正常图')]:
        v=regions[role]['matched']
        rows.append([title]+[f'{v[m]:.1f}' for m in ['components','touch','quarter_positive','false_regions']])
    return table('组别 新增区域数 碰到任一标注 自身≥25%落在标注内 零重叠区域数',rows)
def gallery():
    cards=''
    for i,r in enumerate(read('gallery')):
        title=f"{r['id']}　"
        if r['goal']=='normal':title+='正常图新增面积最大，展示其中最大一块'
        else:title+=f"中心微小标注覆盖 {r['covered']} / {r['size']} 像素"
        cards+=f'<h3>{title}</h3><div class="grid">'
        for j,cap in enumerate(['原始局部','微小标注','4.3 原有候选','4.4 补检后']):
            cards+=f'<figure><img src="gallery/{i}_{j}.png" alt="{cap}"><figcaption>{cap}</figcaption></figure>'
        cards+='</div>'
    return cards
t=tiny['both']['matched'][key]
support=read('support')['summary']
dev=cfg['performance']['matched']
control=read('control')
c=control['summary']
verify=json.loads((D/'verification.json').read_text(encoding='utf-8'))
assert verify['baseline_matches']==len(control['rows'])==196
assert abs(c['lesion_dev']['field_fpr']-stats('lesion_dev')['field_fpr'])<.00001
dtable=table('方案 开发图Dice 新增误报面积',[[label[k],f"{v['dice']:.4f}",f"{v['extra_fpr']:.4%}"] for k,v in dev.items()])
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>4.4 · 高分辨率暗点补检</title>
<style>
*{{box-sizing:border-box}}body{{background:#f1f5f6;color:#173446;margin:0;font-family:"Microsoft YaHei",sans-serif;line-height:1.7}}main{{max-width:1230px;margin:auto;padding:24px}}
header,section{{border-radius:16px;padding:20px 28px;margin-bottom:18px;background:white}}header{{background:#102e3e;color:white}}h1,h2,h3,p{{margin:8px 0 12px}}h1{{font-size:29px}}h2{{font-size:22px}}h3{{font-size:16px}}header b{{color:#66e5d7;font-size:26px}}
.scroll{{overflow:auto}}table{{width:100%;font-size:14px;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:9px;border-bottom:1px solid #deeaeb}}th:first-child,td:first-child{{text-align:left}}th{{background:#e7f4f3;color:#115953}}a{{color:#00655f}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:23px}}figure{{margin:0;text-align:center}}img{{width:100%;display:block}}figcaption{{font-size:14px}}@media(max-width:640px){{main{{padding:8px}}section,header{{padding:14px}}.grid{{grid-template-columns:1fr 1fr}}}}
</style><main><header>数字图像处理　/　拓展任务　/　4.4
<h1>局部网络能找回多少微小暗点？</h1>
<p>以 4.3 三项融合为起点，按开发集选用「{label[key]}」。原先零重叠的 854 个微小区域中，补检触及 <b>{t['any_hit']}</b> 个，其中 <b>{t['covered25']}</b> 个至少覆盖四分之一。</p>
<p>32 张正常图平均误报面积从 {norm('base'):.3%} 变为 {norm(key):.3%}。这些数值用于课程图像处理实验。</p></header>
<section><h2>先看整体效果</h2><p>所有方案都保留原有候选。各行在开发图上按同一误报上限选阈值。召回表示标注像素找回多少，精确率表示圈出的像素有多少落在标注内。右列共用同一组正常图。</p>
<h3>44 张评估图</h3>{field('fresh')}<p>{interval('fresh')}</p>
<h3>40 张确认图</h3>{field('lesion_confirm')}<p>{interval('lesion_confirm')}</p>
<p>整体分割在统一对齐画布按图平均。完全漏检指所有候选均未碰到任何标注。血管内召回仅计算与原有血管掩膜重叠的标注部分。</p></section>
<section><h2>只降低 4.3 的阈值，能得到同样的提升吗？</h2>
<p>在 80 张开发图上匹配误报面积，4.3 的阈值从 0.675 降到 {control['cut']}。此时开发图平均误报面积为 {c['lesion_dev']['field_fpr']:.4%}，补检主方案为 {stats('lesion_dev')['field_fpr']:.4%}。</p>
<p>只放宽阈值后，两组 Dice 分别为 {c['fresh']['dice']:.4f} 和 {c['lesion_confirm']['dice']:.4f}，微小标注触及 {control['any_hit']} 个。新增网络找到了旧模型在相近误报条件下仍然漏掉的区域。<a href="results/control.json">对照数据</a></p></section>
<section><h2>回到原图核对微小标注</h2>
<p>放宽的形状候选碰到 {support['hits']} 个微小标注，同时覆盖正常图平均 {pc(support['normal_fraction'])} 的视野。下表展示筛选后的结果。</p>
{micro()}<p>按原始微动脉瘤标注的连通区域统计，换算到长边 960 后等效直径不超过 3 像素。触及只需重叠 1 个像素，一个大预测可能同时碰到多个标注。覆盖至少四分之一的要求更严格。两组共 65 张图含这类标注。</p>
<h3>新增的区域有多少值得复核</h3>{native()}<p>上表在原图剔除 4.3 已有区域后，按图平均统计新增连通区域，检查其与四类标注并集的重叠。正常图以全视野为阴性。</p></section>
<section><h2>补检阈值对结果的影响</h2>{tradeoff()}
<p>正常图平均新增的独立区域从主比较的 {regions['round_holdout']['matched']['components']:.1f} 个降到严格档的 {regions['round_holdout']['tight']['components']:.1f} 个。若希望减少逐点复核工作量，可在单图输出 outputs.npz 中查看 tight_soft 掩膜。</p>
<p>上表固定「{label[key]}」。严格、主比较与宽松三档分别把开发图平均新增误报面积限制在 0.01、0.05、0.15 个百分点以内。最后一档只最大化开发图 Dice。评估组的实际误报可以超出开发图上限。</p>
<details><summary>查看 80 张开发图上的主方案选择依据</summary>{dtable}</details></section>
<section><h2>对照同一位置</h2><p>黄色标出微小标注，青色是 4.3 原有预测，粉色是本次新增区域。前两张取覆盖数量靠前的图，第三张展示漏检，最后一张展示正常图误报。局部图仅作复核。</p>{gallery()}</section>
<section><h2>复现与限制</h2><p>299 张 DDR 训练图，80 张开发图选阈值，44 张和 40 张分组复核，另有 32 张 RFMiD 正常图。两批评估图在过往实验中都看过，未证明患者级独立。默认入口保留。</p>
<a href="README.md">方法与复现</a>　<a href="results/per_photo.csv">逐图数据</a>　<a href="results/summary.json">分组统计</a>　<a href="results/micro_per_photo.json">微小标注逐图统计</a>　<a href="results/regions.json">新增连通区域</a>　<a href="verification.json">核验</a>　<a href="../trust/index.html">4.3 报告</a>　<a href="../../项目总览.html">项目总览</a></section></main></html>"""
(D/'index.html').write_text(html,encoding='utf-8')
