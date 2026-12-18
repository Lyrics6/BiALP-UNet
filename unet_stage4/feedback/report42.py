"""Stand-alone local experiment report. Only reads verified outputs."""
from scoring42 import *
import re,html
names={'base':'无反馈','global':'仅全局','local':'仅局部','both':'全局 + 局部','trained':'双路 + 重训'}
def pct(v):return f'{v*100:.2f}%'
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def scores(role,mode):
    rows=[]
    for k in (KEYS if mode=='pca' else ALL):
        s=data[role][mode]['stats'][k]
        normal=data['round_holdout'][mode]['stats'][k]
        t=cuts[k] if mode=='tuned' else 1 if mode=='pca' else .70
        rows.append([names[k],t,f"{s['dice']:.4f}",pct(s['recall']),pct(s['precision']),pct(s['MA_recall']),pct(s['HE_recall']),s['misses'],s['covered10'],pct(normal['field_fpr'])])
    return table('方法|阈值|Dice ↑|召回 ↑|精确率 ↑|微动脉瘤 ↑|出血 ↑|漏图 ↓|覆盖≥10% ↑|正常误报 ↓',rows)
def comparisons():
    rows=[]
    for k,label in list(names.items())[1:]+[('both_minus_local','双路相对仅局部'),('retrain_only','重训相对双路'),('interaction','两路交互作用')]:
        vals=[label]
        for role in ['fresh','lesion_confirm']:
            v=data[role]['fixed']['paired'][k]['dice']
            vals.extend([f"{v['difference']:+.4f}",f"{v['lower']:+.4f} 至 {v['upper']:+.4f}",f"{v['higher']} / {v['ties']} / {v['lower_count']}"])
        rows.append(vals)
    return table('方案|44 张差值|95% 区间|升 / 平 / 降|40 张差值|95% 区间|升 / 平 / 降',rows)
def match():
    s=get(P/'matched.json')
    cfg=get(P/'matched_cuts.json')
    rows=[]
    for k in ALL:
        v=[names[k],cfg['cuts'][k],f"{cfg['achieved'][k]*100:.3f}%"]
        for role in ['fresh','lesion_confirm']:
            m=s[role]['stats'][k]
            v.extend([f"{m['dice']:.4f}",pct(m['recall']),m['misses']])
        rows.append(v+[pct(s['round_holdout']['stats'][k]['field_fpr'])])
    return table('方案|阈值|开发误报|44 张 Dice|召回|漏图|40 张 Dice|召回|漏图|正常误报',rows)
def probe():
    s=get(HERE/'probe/summary.json')
    rows=[]
    for k in KEYS:
        rows.append([names[k],f"{data['round_holdout']['quality'][k]['mae']:.4f}"]+[pct(s[k][str(n)+'_'+sign]['mean']) for n in [2,5,12] for sign in ['bright','dark']])
    return table('重建方法|正常 RGB 误差|2 px 亮|2 px 暗|5 px 亮|5 px 暗|12 px 亮|12 px 暗',rows)
def zones():
    s=data['round_holdout']['fixed']['stats']
    return table('方案|整体误报|视盘附近|血管区域|修复区域|视野边缘',[[names[k]]+[f"{s[k][col]*100:.3f}%" for col in ('field_fpr','disc_fpr','vessel_fpr','repair_fpr','rim_fpr')] for k in ALL])
def small():
    s=get(P/'tiny_summary.json')
    rows=[]
    for k in ALL:
        cells=[names[k]]
        for role in ['fresh','lesion_confirm']:
            v=s[role][k]
            cells.extend([f"{v['peak']:.4f}",str(v['any_hit'])+' / '+str(v['n']),v['covered25']])
        rows.append(cells)
    return table('方案|44 张峰值|至少命中 1 像素|覆盖≥25%|40 张峰值|至少命中 1 像素|覆盖≥25%',rows)
def gallery():
    images=[]
    for r in get(HERE/'gallery/index.json'):
        prefix='gallery/'+str(r['n'])+'/'
        figures=[]
        for k,title in [('input','原图'),('base_bg','初始背景'),('map','降低参考权重'),('both_bg','反馈背景'),('base','初次检测'),('local','仅局部'),('both','双路反馈'),('trained','双路 + 重训')]:
            text=''
            if k in ALL:
                s=r['stats'][k]
                text=f"Dice {s['dice']:.4f}" if 'dice' in s else '误报 '+pct(s['field_fpr'])
            figures.append(f'<figure><a href="{prefix+k}_full.png"><img alt="{title}" loading="lazy" src="{prefix+k}.png"></a><figcaption>{title}<br>{text}</figcaption></figure>')
        images.append(f"<h3>{r['title']}　{r['id']}</h3><div class='gallery'>"+''.join(figures)+'</div>')
    return ''.join(images)
def render():
    global data,cuts
    data=get(P/'summary.json')
    cuts=get(P/'selection.json')['cuts']
    note=html.escape((HERE/'findings.txt').read_text(encoding='utf8'))
    doc=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>4.2 · 让 U-Net 参与正常背景重建</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#eff4f5;color:#15354a;font:16px/1.75 "Microsoft YaHei",sans-serif}}
main{{max-width:1280px;margin:auto;padding:20px}}section,header{{background:white;border-radius:16px;margin:16px 0;padding:24px}}
header{{background:#102f46;color:white}}a{{color:#006e68;text-underline-offset:4px}}header a{{color:#8ee6d3}}h1,h2,p{{margin:0 0 14px}}h1{{font-size:clamp(24px,3vw,36px)}}h2{{font-size:22px}}h3{{font-size:17px}}
.scroll{{overflow:auto;margin:10px 0 20px}}table{{width:100%;border-collapse:collapse;font:14px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;white-space:nowrap}}th,td{{text-align:right;padding:9px;border-bottom:1px solid #e1edef}}th{{background:#e6f1f3}}td:first-child,th:first-child{{text-align:left;font-weight:bold;position:sticky;left:0;background:#edf6f6}}tr:hover td{{background:#e9f6eb}}summary{{cursor:pointer;color:#08665b;font-weight:bold;padding:8px}}
.gallery{{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:8px}}figure{{margin:0;text-align:center}}figcaption{{font-size:13px}}img{{width:100%;aspect-ratio:1;object-fit:contain;background:black;image-rendering:pixelated}}.flow{{padding:18px;background:#ecf7f3;color:#015d4e;font-weight:bold;text-align:center}}small{{color:#476579}}@media(max-width:900px){{.gallery{{grid-template-columns:repeat(4,minmax(0,1fr))}}main,section,header{{padding:12px}}}}
</style><main>
<header>数字图像处理 · 第四阶段　/　2026.12.13<h1>让 U-Net 参与正常背景重建，有什么变化</h1>
<p>{note}</p><a href="#main">检测结果</a>　<a href="#quality">重建质量</a>　<a href="#fp">误报核查</a>　<a href="#changes">每步贡献</a>　<a href="#image">典型图片</a>　<a href="README.md">复现说明</a></header>
<section><h2>只反馈一次，分开测量每一步</h2>
<p class="flow">初始 PCA 背景 → 960 U-Net 定位可疑区域 → 减少可疑像素对背景的影响 → 第二次 PCA 重建 → 第二次检测</p>
<p>第一轮连续分数越高，减权越多。每个位置至少保留原参考权重的一成。视盘、修复区域和视野边缘的减权更保守。观察范围、双中心和 PCA 基底保持不变。全局和局部两个开关独立比较。</p>
<p>前四组使用相同的原网络。最后一组与双路反馈共用同一幅背景，换成专门在反馈背景上训练的网络。299 张训练图分为三折，每张训练图的反馈由没有用它训练的网络生成。没有用人工病灶轮廓修改 PCA 权重。</p></section>
<section id="main"><h2>主对照　·　44 张 DDR 验证图</h2>{scores('fresh','fixed')}
<p>Dice 衡量区域重合。召回表示找回了多少标注，精确率表示候选中有多少命中标注。微动脉瘤和出血两列是对应标注的像素召回。漏图指没有命中任何标注像素。覆盖≥10% 统计至少命中一成标注的图数。正常误报来自另 32 张 RFMiD 正常图。</p>
<h2>复核　·　40 张原确认图</h2>{scores('lesion_confirm','fixed')}
<details><summary>用开发集重新选择阈值</summary>44 张验证图{scores('fresh','tuned')}40 张确认图{scores('lesion_confirm','tuned')}</details>
<details><summary>80 张开发图与原 120 张</summary>80 张开发图{scores('lesion_dev','fixed')}原 120 张，包含开发集{scores('previous120','fixed')}</details></section>
<section id="quality"><h2>背景有没有把异常一起复制进去</h2>
<p>在 32 张正常照片各加入 6 个模拟亮暗斑点，固定中心和质量信息。表内百分数为背景跟随斑点亮度变化的比例，越接近零越好。像素数为斑点半径。正常 RGB 误差在未加斑点的图上计算，越小越好。</p>{probe()}
<p>半径 5 像素的斑点改善主要来自局部反馈。大暗斑的平均复制比例没有降低。模拟点能检验重建反应，不能代替真实标注上的检测成绩。</p>
<details open><summary>只看 PCA 差异产生的候选</summary><p>仍以原 PCA 分数超过 1 为候选。后面三组已使用第一轮 U-Net 信息，尚未运行第二次网络检测。</p>44 张验证图{scores('fresh','pca')}40 张确认图{scores('lesion_confirm','pca')}</details></section>
<section id="fp"><h2>误报集中在哪里</h2>
<p>在 32 张正常图上分别统计各区域内被标出的面积占比。视盘附近指距对齐视盘中心 45 像素内，视野边缘指距边界不足 12 像素。几个区域有重叠，不能相加。</p>{zones()}
<h2>控制开发集误报后再比较</h2><p>看到原网络反馈后误报上升，追加这项试验。用 80 张开发图的非病灶像素确定阈值，尽量与基准的平均误报率相同。验证集和正常图上的误报率仍可不同。</p>{match()}
<h2>复查 4.1 中最小的微动脉瘤区域</h2><p>沿用同一批人工标注连通区域，等效直径换算到 960 长边后不超过 3 像素。对原图坐标的网络响应使用 0.70 阈值，峰值为区域内最高响应。标注连通区域数并不等同于实际病灶数。</p>{small()}</section>
<section id="changes"><h2>每步贡献　·　平均 Dice 差值</h2><p>前四行相对无反馈基准。重训相对双路只改变第二次检测网络。交互作用是双路增量减去两项单独增量之和。</p>{comparisons()}
<small>按照片配对重采样 10,000 次。区间跨零时，方向仍有不确定性。区间未涵盖训练随机性和多次比较的影响。两批验证照片均在以往实验中使用过，未用于本轮训练和选阈值。</small></section>
<section id="image"><h2>逐图看变化</h2><p>选取 44 张验证图中相对基准提升和下降最多的样例，另列正常图误报增加最多的例子。每列均取同一位置的 128 × 128 局部，点击查看全图。减权图越亮，PCA 越少参考该位置。青绿为漏标，橙色为误报，白色为命中。分数按整图计算。</p>{gallery()}</section>
<section><h2>实验文件</h2><a href="results/per_photo.csv">逐图记录</a>　<a href="results/summary.json">完整统计</a>　<a href="results/matched.json">开发误报匹配</a>　<a href="probe/summary.json">模拟斑点</a>　<a href="verification.json">核验记录</a>　<a href="run_image.py">原图入口</a>　<a href="../resolution/index.html">4.1 报告</a>　<a href="../../项目总览.html">项目总览</a></section></main></html>"""
    missing=[p for p in re.findall(r'(?:href|src)="([^"]+)"',doc) if not p.startswith('#') and not (HERE/p).is_file()]
    assert not missing,missing
    (HERE/'index.html').write_text(doc,encoding='utf8')
    print('Report ready')
if __name__=='__main__':render()
