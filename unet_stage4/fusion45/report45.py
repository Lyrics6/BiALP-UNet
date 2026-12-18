from pathlib import Path
import json
D=Path(__file__).resolve().parent
def read(k):return json.loads((D/'results'/(k+'.json')).read_text(encoding='utf-8'))
s=read('summary')
t=read('micro')['summary']
n=read('normal')['summary']
cfg=read('selection')
keys=list(cfg['cuts'])
assert cfg['primary']=='ED' and (D/'verification.json').exists()
tags={'G':'全局 PCA','L':'局部 PCA','U':'原图 U-Net','D':'高分辨率暗点','E':'4.3 完整输出'}
refs={'base':'4.3 三项融合','standard':'4.4 标准','strict':'4.4 严格'}
def name(k):return refs[k] if k in refs else k+'　'+'＋'.join(tags[x] for x in k)
def stats(g,k):return s[g]['stats'][k]
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in head.split())+'</tr></thead><tbody>'+''.join('<tr'+(' class="best"' if row[0].startswith('ED　') else '')+'>'+''.join(f'<td>{v}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def ranking(arms):
    rows=[]
    for k in arms:
        rows.append([name(k)]+[f"{stats(g,k)['dice']:.4f}" for g in ['lesion_dev','fresh','lesion_confirm']]+[f"{stats('round_holdout',k)['field_fpr']:.3%}",t[k]['any_hit'],t[k]['covered25']])
    return table('输入 开发80 评估44 确认40 正常误报面积 触及/854 覆盖≥25%/854',rows)
def marginal():
    rows=[]
    for k in 'GLUD':
        vals=[s[g]['effects'][m+k]['dice'] for m in ['average_','remove_'] for g in ['fresh','lesion_confirm']]
        rows.append([tags[k]]+[f"{x['difference']:+.4f}" for x in vals])
    return table('新增方法 平均贡献·44 平均贡献·40 其余三路齐全·44 其余三路齐全·40',rows)
def bygroup():
    rows=[]
    for g,count in [('fresh',44),('lesion_confirm',40)]:
        for k in ['standard','GLUD','ED','GLED']:
            v=stats(g,k)
            rows.append([name(k),count]+[f'{v[z]:.2%}' for z in ['precision','recall','MA_recall','HE_recall','EX_recall','SE_recall']]+[v['misses']])
    return table('方法 照片 精确率 召回率 微动脉瘤召回 出血召回 硬渗出召回 软渗出召回 完全漏检',rows)
def normals():
    rows=[[name(k),f"{v['components']:.2f}",f"{v['extra']:.2f}",f"{v['area']:.3%}"] for k,v in n.items()]
    return table('方法 全部区域数 相对4.3新增数 误报面积',rows)
def paired(g):
    x=s[g]['effects']['ED-standard']['dice']
    return f"{x['n']} 张里有 {x['higher']} 张改善、{x['lower_count']} 张退步。平均差 {x['difference']:+.4f}，配对重采样 95% 区间为 {x['lower']:+.4f} 至 {x['upper']:+.4f}。"
def gallery():
    body=''
    titles=['44 张中 Dice 提升最多','40 张中 Dice 下降最多','正常图误报面积下降最多','正常图误报面积增加最多']
    for i,r in enumerate(read('gallery')):
        fmt='.4f' if i<2 else '.3%'
        body+=f"<h3>{titles[i]}　{r['id']}</h3><p>整图指标从 {r['old']:{fmt}} 变为 {r['new']:{fmt}}</p><div class='grid'>"
        for j,caption in enumerate(['原图局部','人工标注' if i<2 else '正常图，无标注','4.4 标准','4.5 推荐 ED']):
            body+=f'<figure><img src="gallery/{i}_{j}.png" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
        body+='</div>'
    return body
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>4.5 四路病灶检测融合</title>
<style>*{{box-sizing:border-box}}body{{background:#f1f5f6;color:#153348;font:16px/1.7 "Microsoft YaHei",sans-serif;margin:0}}main{{max-width:1250px;padding:24px;margin:auto}}section,header{{background:white;padding:22px 28px;border-radius:16px;margin-bottom:19px}}header{{background:#0d2c3f;color:white}}h1,h2,h3,p{{margin:8px 0 12px}}h1{{font-size:29px}}h2{{font-size:22px}}h3{{font-size:16px}}header b{{color:#61e4cf;font-size:23px}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px;width:100%;white-space:nowrap}}td,th{{text-align:right;border-bottom:1px solid #dae6e9;padding:9px}}td:first-child,th:first-child{{text-align:left}}th,.best{{background:#e6f5f2;color:#095850}}.best{{font-weight:bold}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin-bottom:25px}}figure{{margin:0;text-align:center}}img{{width:100%;display:block}}a{{color:#006554}}summary{{cursor:pointer;font-weight:bold}}@media(max-width:700px){{main,header,section{{padding:10px}}.grid{{grid-template-columns:1fr 1fr}}}}</style>
<main><header>数字图像处理　/　拓展任务　/　4.5
<h1>哪些方法能减少误报，同时保留病灶？</h1>
<p>开发集选出 ED，联合判断 4.3 的连续输出与高分辨率暗点响应。正常图原图误报面积从 <b>{n['standard']['area']:.3%}</b> 降到 <b>{n['ED']['area']:.3%}</b>。44 张评估图的 Dice 提高，40 张确认图略降。</p>
<p>在两组图中均有退步案例。保留 4.4 对照及原项目默认入口。</p></header>
<section><h2>01　先看主要方案</h2>
<p>G 为全局 PCA，L 为局部 PCA，U 为原图 U-Net，D 为高分辨率暗点网络，E 为已经使用 PCA 的 4.3 输出。4.4 标准取两路候选并集，ED 重新估计每个位置的分数，允许撤回两个分支的误报。</p>
{ranking(['base','standard','strict','UD','GLUD','ED','GLED'])}
<p>前三列数字是逐图平均 Dice，越高越好。误报面积在统一画布统计，越低越好。最后两列在原图复核同一批微小标注。浅绿行是按开发集预选的主方案。</p>
<p>{paired('fresh')}<br>{paired('lesion_confirm')}</p></section>
<section><h2>02　拆开看每一路的贡献</h2>
{marginal()}<p>平均贡献是对另外三路的七种非空组合分别加入该方法后，Dice 变化的平均值。右两列只比较四路齐全与缺少该路的差异。原图网络和暗点网络贡献最大。已有两个网络时，加入 PCA 的收益取决于照片组和组合方式。</p>
<h3>单路、双路、三路和四路的全部 15 种组合</h3>{ranking(keys[:15])}
<p>每种组合使用独立训练、同等规模的像素分类器。这里的单路成绩也经过融合层校准。字母 E 内已有 PCA 和 U-Net，单独放在主表中，避免重复计算 PCA 的贡献。</p></section>
<section><h2>03　哪些病灶得到改善</h2>{bygroup()}
<p>每类召回按含该类标注的照片平均。完全漏检指预测与全部标注的交集为空。微小标注按长边换算到 960 时等效直径不超过 3 像素的微动脉瘤连通域定义。一个预测可能接触多个标注，触及不等同于一对一检出。</p>
<p>ED 触及 {t['ED']['any_hit']} 个，少于 4.4 的 {t['standard']['any_hit']} 个。覆盖至少四分之一的有 {t['ED']['covered25']} 个，高于 4.4 的 {t['standard']['covered25']} 个。对微小区域的改善有限。</p></section>
<section><h2>04　正常图上的误报</h2>{normals()}
<p>这里在 32 张正常图的原始分辨率下复核，每张图都只统计有效视野内的候选。新增数先扣去 4.3 原有预测，再数连通区域，不能和总数直接相减。统一画布上的像素与原图采样不同，面积也会略有差别。</p></section>
<section><h2>05　查看改善和退步的例子</h2><p>黄色表示人工标注，青色是算法预测。裁剪来自统一评估画布，选取变化最集中的位置。正常图按全视野阴性处理。</p>{gallery()}</section>
<section><h2>06　实验边界与文件</h2>
<p>基础网络沿用 299 张 DDR 训练图。80 张开发图用于训练和校准融合层，分四折，每次用 60 张训练、20 张留出。按留出预测平均 Dice 选阈值，平均误报率以 4.4 标准版为上限。最后取四个模型的平均分数。44 张、40 张与 32 张不参与融合层训练或选阈值，但在过往实验中已经看过。没有新盲测或患者级独立性保证。数据用于课程实验。</p>
<a href="README.md">运行说明</a>　<a href="results/per_photo.csv">逐图数据</a>　<a href="results/summary.json">分组与差异</a>　<a href="results/selection.json">阈值</a>　<a href="results/micro.json">微小区域</a>　<a href="results/normal.json">正常图</a>　<a href="verification.json">核验</a>　<a href="../dark/index.html">4.4</a>　<a href="../../项目总览.html">项目总览</a></section></main></html>"""
(D/'index.html').write_text(html,encoding='utf-8')
