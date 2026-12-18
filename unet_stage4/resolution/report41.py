from metrics41 import *
import re,html
def name(k):return k[:-1]+(' 整图' if k[-1]=='F' else ' 滑窗')
def pct(v):return f'{v*100:.2f}%'
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def scoreboard(data,role,mode='stats',native=False):
    rows=[]
    for k in KEYS:
        s=data[role][mode]['stats'][k]
        normal=main['round_holdout'][mode]['stats'][k]
        extra=[] if native else [pct(normal['field_fpr'])]
        rows.append([name(k),cuts[k] if mode=='stats' else .7,f"{s['dice']:.4f}",pct(s['recall']),pct(s['precision']),pct(s['MA_recall']),pct(s['HE_recall']),s['misses'],s['covered10']]+extra)
    return table('输入与推理|阈值|Dice ↑|召回 ↑|精确率 ↑|微动脉瘤 ↑|出血 ↑|漏图 ↓|覆盖≥10% ↑'+('' if native else '|正常误报 ↓'),rows)
def interval(m):return f"{m['lower']:+.4f} 至 {m['upper']:+.4f}"
def contrasts(data,mode='stats'):
    labels=['只切窗 · 960','只提至 1536','1536 下再切窗','1536 与滑窗合用','1536 交互作用','只提至 1920','1920 下再切窗','1920 与滑窗合用','1920 交互作用']
    rows=[]
    for label,(key,z) in zip(labels,data['fresh'][mode]['paired'].items(),strict=True):
        p=z['dice']
        t=data['lesion_confirm'][mode]['paired'][key]['dice']
        rows.append([label,f"{p['difference']:+.4f}",interval(p),f"{p['higher']} / {p['ties']} / {p['lower_count']}",f"{t['difference']:+.4f}",interval(t)])
    return table('对照|44 张差值|95% 区间|提高 / 持平 / 下降|40 张差值|95% 区间',rows)
def micro():
    data=get(RESULT/'ma_summary.json')
    lines=[]
    for role in ['fresh','lesion_confirm']:
        z=data[role]['tiny']
        lines.append(f"<p>{'44 张验证图' if role=='fresh' else '40 张确认图'}中，共 {z['images']} 张包含符合条件的微小区域，合计 {z['components']} 个。</p>")
        lines.append(table('方案|小区域像素召回|覆盖至少四分之一的区域数|较大区域像素召回',[
          [name(k),pct(z['stats'][k]['macro_pixel']),str(z['stats'][k]['covered25'])+' / '+str(z['components']),pct(data[role]['larger']['stats'][k]['macro_pixel'])] for k in KEYS]))
    return ''.join(lines)
def mixed():
    z=get(HERE/'multiscale/summary.json')
    limits=get(HERE/'multiscale/selection.json')['cut']
    rows=[]
    for key,title in [('base','960 整图'),('meanF','三档整图平均'),('meanW','三档滑窗平均')]:
        x=z['fresh']['stats'][key]
        y=z['lesion_confirm']['stats'][key]
        rows.append([title,limits.get(key,.7),f"{x['dice']:.4f}",x['misses'],pct(x['MA_recall']),f"{y['dice']:.4f}",y['misses'],pct(z['round_holdout']['stats'][key]['field_fpr'])])
    return table('方法|阈值|44 张 Dice|漏图|微动脉瘤|40 张 Dice|漏图|正常误报',rows)
def gallery():
    out=[]
    for r in get(HERE/'gallery/index.json'):
        path='gallery/'+r['folder']+'/'
        def figure(label,src,href,score=''):
            return f'<figure><a href="{path+href}.png"><img alt="{label}" src="{path+src}.png"></a><figcaption>{label}<br>{score}</figcaption></figure>'
        imgs=figure('整图定位','location','location')+figure('原图局部','input','input')
        imgs+=''.join(figure(name(k),k,k+'_full',f"Dice {r['dice'][k]:.4f}") for k in KEYS)
        out.append(f"<h3>{r['label']}　{r['id']}</h3><div class='figs'>{imgs}</div>")
    return ''.join(out)
def render():
    global main,cuts
    main=get(RESULT/'summary.json')
    native=get(HERE/'native/summary.json')
    cuts=get(RESULT/'selection.json')['cut']
    message=html.escape((HERE/'findings.txt').read_text(encoding='utf8'))
    best=max(KEYS,key=lambda k:main['lesion_dev']['stats']['stats'][k]['dice'])
    cost=table('方案|每图窗口数|44 张中位秒数|正常图误报面积',[[name(k),1 if k.endswith('F') else len(coords(int(k[:-1]))),round(main['fresh']['stats']['stats'][k]['median_seconds'],3),pct(main['round_holdout']['stats']['stats'][k]['field_fpr'])] for k in KEYS])
    doc=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>4.1 · 输入分辨率与局部滑窗</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f0f4f6;color:#18354b;font:16px/1.7 "Microsoft YaHei",sans-serif}}
main{{max-width:1250px;margin:auto;padding:20px}}section,header{{background:white;border-radius:14px;margin:16px 0;padding:24px}}
header{{background:#123249;color:white}}a{{color:#006d65;text-underline-offset:4px}}header a{{color:#86f0dd}}h1,h2,p{{margin:0 0 14px}}h1{{font-size:clamp(24px,3vw,36px)}}h2{{font-size:22px}}h3{{font-size:17px}}
.scroll{{overflow:auto;margin:10px 0 20px}}table{{width:100%;border-collapse:collapse;font:14px/1.5 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;white-space:nowrap}}th,td{{text-align:right;padding:9px;border-bottom:1px solid #e1edef}}th{{background:#e6f1f3}}td:first-child,th:first-child{{text-align:left;font-weight:bold;position:sticky;left:0;background:#edf6f6}}tr:hover td{{background:#e9f6eb}}summary{{cursor:pointer;color:#08665b;font-weight:bold;padding:8px}}.figs{{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:8px}}figure{{margin:0;text-align:center}}figcaption{{font-size:13px}}img{{width:100%;aspect-ratio:1;object-fit:contain;background:black;image-rendering:pixelated}}small{{color:#456173}}@media(max-width:900px){{.figs{{grid-template-columns:repeat(4,minmax(0,1fr))}}main,section,header{{padding:12px}}}}
</style><main>
<header>数字图像处理 · 4.1　/　2026.12.13<h1>提高分辨率和局部滑窗，各自带来了什么</h1>
<p>{message}</p><a href="#groups">六组结果</a>　<a href="#effect">独立贡献</a>　<a href="#native">原图评分</a>　<a href="#small">微小病灶</a>　<a href="#photos">逐图对照</a>　<a href="README.md">运行方法</a></header>
<section id="groups"><h2>六组结果　·　44 张 DDR 验证图</h2>
<p>复用 960 的 PCA 引导网络，另用相同的 299 张训练图训练 1536、1920 两个模型。每档整图和滑窗共享权重。原图与训练标注从原始文件重采样，沿用上一轮 PCA 信息。所有模型均训练 1,600 步。</p>
{scoreboard(main,'fresh')}
<p>Dice 看预测和标注的重合，召回看找出了多少，精确率看找出的区域中有多少正确。漏图指整图命中 0 个标注像素。覆盖≥10% 表示至少命中一成标注面积的照片数。微动脉瘤和出血为全部候选在该类标注上的像素召回。正常误报为另 32 张正常图的候选面积占视野比例。</p>
<h2>复核　·　40 张原确认图</h2>{scoreboard(main,'lesion_confirm')}
<details><summary>统一使用 0.70 阈值</summary>44 张验证图{scoreboard(main,'fresh','fixed')}40 张确认图{scoreboard(main,'lesion_confirm','fixed')}</details>
<details><summary>开发与历史数据</summary>80 张开发图，仅以其平均 Dice 选择阈值。开发分最高的是 {name(best)}。{scoreboard(main,'lesion_dev')}原 120 张，包含开发 80 张{scoreboard(main,'previous120')}</details></section>
<section id="effect"><h2>分开算每个因素的贡献</h2><p>表内为平均 Dice 的绝对变化。单独提高分辨率及两项合用都与 960 整图比较。再切窗与同档整图比较。交互作用表示高分辨率下的切窗收益减去 960 下的切窗收益。</p>{contrasts(main)}
<small>按图配对重采样 10,000 次。区间跨零时差异方向仍不明确。区间未计入随机种子、阈值选择和多组尝试带来的不确定性。</small>
<details><summary>固定 0.70 阈值的贡献</summary>{contrasts(main,'fixed')}</details></section>
<section id="native"><h2>换回原图尺寸复核</h2><p>主表沿用 1024 × 762 对齐画布。这里将连续预测映回原照片，在对应可见视野内与原始标注比较，沿用同一阈值。两种评分网格的数值应分开看。</p>44 张验证图{scoreboard(native,'fresh',native=True)}40 张确认图{scoreboard(native,'lesion_confirm',native=True)}
<details><summary>原图尺寸配对变化</summary>{contrasts(native)}</details></section>
<section id="small"><h2>微小病灶能看得更清楚吗</h2><p>将原图微动脉瘤标注分成连通区域，等效直径投影到 960 长边后不超过 3 像素的归入小区域。用原图坐标评分。区域数只作辅助观察，不能直接当成病灶个数。</p>{micro()}<p>六组在最小一组标注内的最高响应为 0.662，均低于 0.70。先在标注坐标取样，再将整张响应图放回原图尺寸独立计数，结果一致。未命中不代表模型完全没有响应。<a href="results/ma_audit.json">查看独立计数</a></p></section>
<section><h2>补充检查　·　三档结果能否互补</h2><p>看到 1536 结果后追加。对同一位置的三个连续响应等权平均，只在 80 张开发图上选择阈值。微动脉瘤列来自 44 张验证图。</p>{mixed()}<a href="multiscale/summary.json">查看补充统计</a></section>
<section id="photos"><h2>改善和下降明显的例子</h2><p>按验证图中相对 960 整图的 Dice 变化挑选。方框定位同一局部，青绿为漏标，橙色为误报，白色为命中。下方分数按整图计算。点击可看全图。</p>{gallery()}</section>
<section><h2>计算成本与实验边界</h2>{cost}
<p>滑窗大小 384×384，步长 288，重叠区域加权平均。时间包含网络前向和合并，不包含基础部分、PCA 和图像预处理。训练与评估部分并发，耗时仅供参考。相同大小的训练块在不同网格上覆盖的视野不同。此处比较的是各档重新训练后的整套方案。</p>
<p>两批验证图均为历史实验用图，未参与本轮训练与选阈值，结果不能作为新数据库的泛化成绩。此前各阶段和默认方案保持不变。</p>
<a href="results/per_photo.csv">逐图数据</a>　<a href="native/per_photo.csv">原图复核</a>　<a href="results/summary.json">完整统计</a>　<a href="verification.json">核验</a>　<a href="run_image.py">单图入口</a>　<a href="../ablation/index.html">上轮结果</a>　<a href="../../项目总览.html">项目总览</a></section></main></html>"""
    missing=[p for p in re.findall(r'(?:href|src)="([^"]+)"',doc) if not p.startswith('#') and not (HERE/p).is_file()]
    assert not missing,missing
    (HERE/'index.html').write_text(doc,encoding='utf8')
    print('Report links OK')
if __name__=='__main__':render()
