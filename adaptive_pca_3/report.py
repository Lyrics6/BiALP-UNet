"""Static, reproducible report. Works without a web server."""
import json
from pathlib import Path
from html import escape
H=Path(__file__).resolve().parent
def read(p):return json.loads((H/p).read_text(encoding='utf8'))
s=read('results/summary.json')
chosen=s['selected']
names={'baseline':'原第一＋二阶段','local':'仅局部 PCA','blend':'全局＋局部','adaptive':'加大范围遮挡检查','contrast':'分开计算亮暗差异','detail':'再做方向与对比度修正'}
def pct(x):return f'{x:.2%}'
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+k+'</th>' for k in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def score(group):
    part=s[group]
    rows=[]
    for key,name in names.items():
        a=part['stats'][key]
        rows.append([name+(' • 选定' if key==chosen else ''),f"{a['dice']:.5f}",pct(a['recall']),pct(a['precision']),f"{a['ap']:.5f}",a['zero_hits']])
    msg=''
    for k in dict.fromkeys(('adaptive',chosen)):
        d=part['comparisons'][k]['dice']
        lo,hi=d['ci95']
        msg+=f"""<p>{names[k]}相对原方法的 Dice 变化为 <b>{d['diff']:+.5f}</b>，95% 区间 [{lo:+.5f}, {hi:+.5f}]。{d['higher']} 张提高，{d['lower']} 张下降，{d['ties']} 张持平。</p>"""
    return table('方法|Dice ↑|召回率 ↑|精确率 ↑|AP ↑|零命中图 ↓',rows)+msg
def normal():
    return table('方法|全视野|视盘附近|视野边缘',[[name,*[f"{s['round_holdout']['stats'][k][z+'_fpr']:.3%}" for z in ('field','disc','edge')]] for k,name in names.items()])
def synthetic():
    rows=[]
    for k,a in s['probe'].items():
        rows.append([names[k],f"{a['clean_mae']:.3f}",f"{a['green_mae']:.3f}",*[pct((a['copied'][str(rad)+'_bright']+a['copied'][str(rad)+'_dark'])/2) for rad in (2,5,12)]])
    return table('背景模型|RGB 误差 ↓|绿通道误差 ↓|半径 2 px|半径 5 px|半径 12 px',rows)
def examples():
    html=''
    for r in read('gallery/index.json'):
        id=r['id']
        name=escape(id)
        html+=f'<article id="{name}"><h3>{escape(r["label"])}　<small>{name}</small></h3>'
        pictures=[('input','输入'),('background','自适应背景'),('mix','全局权重，黄色较高')]
        if 'baseline' in r:
            html+=f"<p>Dice　{r['baseline']:.4f} → {r[chosen]:.4f}</p>"
            pictures+=[('old','原预测与标注'),('new','新预测与标注'),('after','新响应图')]
        else:pictures+=[('before','原响应图'),('after','新响应图'),('local','局部估计')]
        html+='<div class="grid">'
        for key,text in pictures:
            file='gallery/'+name+'/'+key+'.png'
            assert (H/file).exists()
            html+=f'<figure><a href="{file}"><img loading="lazy" src="{file}" alt="{text}"></a><figcaption>{text}</figcaption></figure>'
        html+='</div></article>'
    return html
metrics=s['DDR']['stats']
missed=read('results/missed.json')
def misses():
    records=[]
    for r in missed:
        id=r['id']
        base=f'gallery/{id}/miss/'
        pics=[f'<a href="{base}{name}.png"><img style="width:112px" src="{base}{name}.png" alt="{name}"></a>' for name in ('input','mask','score')]
        records.append([id,r['types'],r['pixels'],f"{r['peak_on_truth']:.3f}",*pics])
    return table('照片|标注|总像素|最高响应比|输入|人工与预测|热图',records)
def types():
    return table('病灶类别|原召回率|新召回率',[[label,*[pct(metrics[k][tag+'_recall']) for k in ['baseline',chosen]]] for tag,label in [('MA','微动脉瘤 MA'),('HE','出血 HE'),('EX','硬性渗出 EX'),('SE','软性渗出 SE')]])
def matched():
    m=read('matched/results.json')['summary']
    rows=[]
    for group,name in [('lesion_dev','80 张开发图'),('lesion_confirm','40 张原确认图'),('DDR','合计')]:
        z=s[group]['stats']
        rows.append([name,*[f'{x:.5f}' for x in (z['baseline']['dice'],z['adaptive']['dice'],m[group]['dice'],z['detail']['dice'])]])
    change=m['DDR']['new_minus_old']
    lo,hi=change['ci95']
    return table('平均 Dice|旧背景＋旧评分|新背景＋旧评分|旧背景＋新评分|新背景＋新评分',rows)+f'<p>补做的对照保留新评分所需的多尺度局部特征，只替换最终背景图，并按相同规则重新校准。新评分下换用新背景的平均差值为 {change["diff"]:+.5f}，95% 区间 [{lo:+.5f}, {hi:+.5f}]。此项在主实验结束后进行，不参与方案选择。</p>'
coverage=s['DDR']['coverage']
t=s['zero_hit_transition'][chosen]
a,b=metrics['baseline'],metrics[chosen]
d=s['DDR']['comparisons'][chosen]['dice']
conclusion='总体差异仍有不确定性' if d['ci95'][0]<=0<=d['ci95'][1] else ('本轮平均重合度提高' if d['diff']>0 else '本轮平均重合度下降')
page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>自适应 PCA 评估</title>
<style>
*{{box-sizing:border-box}}body{{background:#f1f4f6;color:#1c3347;font:16px/1.75 "Microsoft YaHei",sans-serif;margin:0}}main{{max-width:1140px;margin:auto;padding:22px 16px}}section,header{{background:white;padding:24px 30px;margin:18px 0;border-radius:16px}}header{{background:#0d3342;color:white}}h1,h2,h3,p{{margin:6px 0 12px}}header b,header small{{color:#9fe9cc}}h1{{font-size:30px}}h2{{font-size:22px}}small,figcaption{{font-weight:400;color:#546b7b;font-size:14px}}nav a{{margin-right:16px;white-space:nowrap}}a{{color:#006581}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;margin:10px 0;font-variant-numeric:tabular-nums}}td,th{{padding:8px 10px;text-align:right;border-bottom:1px solid #dae5ed}}td:first-child,th:first-child{{text-align:left}}th{{background:#eef4f6}}tr:hover{{background:#e6f8f1}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}figure{{margin:0;text-align:center}}img{{width:100%;display:block;border-radius:8px}}article{{padding-top:18px}}summary{{cursor:pointer;font-weight:bold}}@media(max-width:680px){{.grid{{grid-template-columns:1fr}}section,header{{padding:15px}}h1{{font-size:24px}}}}</style>
<main><nav><a href="../项目总览.html">项目总览</a><a href="#background">背景重建</a><a href="#eval">病灶定位</a><a href="#gallery">看图</a><a href="README.md">运行说明</a></nav>
<header><small>第三阶段　／　2026-12-13　／　全部融合输入</small>
<h1>自适应 PCA　{conclusion}</h1>
<p>120 张 DDR 的平均 Dice 从 <b>{a['dice']:.5f}</b> 变为 <b>{b['dice']:.5f}</b>。候选和标注完全不重合的照片从 {a['zero_hits']} 张变成 {b['zero_hits']} 张。原来漏掉的图中有 {t['recovered']} 张出现重合，另有 {t['new_misses']} 张新漏检。</p>
<p>主要提升来自多尺度局部特征和新的差异评分。用同一套新评分，旧背景达到 0.18943，新背景达到 0.19539。后者在 40 张原确认图上略低，现有数据还不能证明新背景稳定占优。</p>
<p>第三阶段选定的评分方式为「{names[chosen]}」。第一、二阶段的入口和参数保持原样。本轮测的是异常区域定位。</p></header>
<section id="background"><h2>背景能否还原正常结构，同时保留异常信号</h2>
<p>同一张图的每个像素都能使用三种大小的周围区域推算正常颜色。视野不完整或定位不稳定时减少全局权重。当周围可能也有异常时，再遮住中心 45 × 45 像素，检查更远处的估计。</p>
<p>120 张图中，单用全局模板平均覆盖 {pct(coverage['global_only_support'])}，补入局部预测后有依据的区域占 {coverage['valid']:.5%}，共 {s['DDR']['missing_pixels']} 个视野内像素缺乏依据。周围信息较少的像素占 {pct(coverage['context_thin'])}。覆盖充分不保证估计正确。</p>
{synthetic()}
<p>前两列是 32 张正常图中背景与输入的平均绝对误差。后三列是在分析图上分别加入亮点和暗点后，背景随之变化的比例。越接近零，待检测的变化越能保留在差异图中。每个大小都比较 32 对亮暗点，共 192 个模拟点。这项实验固定了上游质量权重。</p></section>
<section id="eval"><h2>哪些改动对真实标注有帮助</h2>
<p>前四行使用同一种差异计算方法，用来分辨背景建模本身的贡献。最后两行保留第四行的背景，改变差异的读法。各新分支均用原来的两组 32 张正常图估计空间噪声和设定阈值。选定方案只依据 80 张开发图的 Dice，在后三行中选出。</p>
<h3>分开比较背景与评分</h3>{matched()}
<p>补充对照在 32 张正常图上的全视野像素误报率为 0.539%，视盘附近为 0.269%。采用新背景时分别为 0.701% 和 0.586%。<a href="matched/results.json">补充对照数据</a></p>
<h3>40 张原确认图</h3>{score('lesion_confirm')}
<h3>120 张合计</h3>{score('DDR')}
<details><summary>80 张开发图</summary>{score('lesion_dev')}</details>
<p>逐图计分再平均。Dice 描述重合度，召回率看标注像素找回多少，精确率看候选像素中有多少正确。AP 衡量不同阈值下的表现。差值区间由 10,000 次按图配对重采样得到。原确认图在早期项目里使用过，全部结果只用于同图对比。</p>
<h3>32 张正常图上被误标的像素比例</h3>{normal()}<p>全视野、视盘中心附近 36 像素及视野边缘 12 像素内分别计算，越低越好。正常图只有图像级标签。</p></section>
<section id="gallery"><h2>从输入到背景，再看候选和标注</h2><p>蓝绿色表示漏掉的标注，橙色表示多报，白色表示命中。热图显示相对各自阈值的强度。点击图片查看大图。081 新版没有像素超过阈值，只有中心标注，无法判断病灶是否漏检。其他样例从开发集按分数变化选取。</p>{examples()}</section>
<section><h2>哪些病灶还容易漏掉</h2>{types()}<p>每种病灶只统计含对应标注的照片。完全未命中的 8 张中有 6 张的人工轮廓合计不超过 38 像素，全部标注像素均有背景支持。最高响应比是人工轮廓内的最高分除以阈值，超过 1 才会被标为候选。每行显示最大连通标注附近的 128 × 128 区域。</p>{misses()}<a href="results/missed.csv">零命中图明细</a></section>
<section><h2>可追溯结果</h2><p>拟合数据来自 124 张正常图，共 571,392 组局部样本。每种尺度保留 18 维，原有的 32 维全局模型不变。未用病灶轮廓训练 PCA。缺少背景支持的像素按零响应参加全视野评价。</p>
<nav><a href="results/per_photo.csv">逐图数据</a><a href="results/summary.json">全部统计</a><a href="model/selection.json">评分选择</a><a href="verification.json">核验记录</a><a href="../basic_fusion/index.html">前两阶段</a></nav></section></main></html>"""
(H/'index.html').write_text(page,encoding='utf8')
print('Saved',H/'index.html')
