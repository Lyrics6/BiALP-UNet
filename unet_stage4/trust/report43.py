"""Generate an offline review. Read the locked measurements only."""
from measure43 import *
import html,re
NAMES={'base':'960 原版','feedback':'4.2 双路反馈','A':'A 血管保护','B':'B 一致性','C':'C 学习权重','AB':'A + B','AC':'A + C','BC':'B + C','ABC':'A + B + C','average':'三路等权','raw':'仅原图'}
def pct(x):return f'{100*x:.2f}%'
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def score(role,mode='fixed'):
    rows=[]
    for k in METHODS:
        s=data[role][mode]['stats'][k]
        n=data['round_holdout'][mode]['stats'][k]
        rows.append([NAMES[k],cuts[mode][k],f"{s['dice']:.4f}",pct(s['recall']),pct(s['precision']),pct(s['MA_recall']),pct(s['HE_recall']),s['misses'],s['covered10'],pct(n['field_fpr'])])
    return table('方法|阈值|Dice ↑|召回 ↑|精确率 ↑|微动脉瘤 ↑|出血 ↑|漏图 ↓|覆盖≥10% ↑|正常误报 ↓',rows)
def effects():
    rows=[]
    for k in 'ABC':
        comp='mean_'+k
        v=data['fresh']['fixed']['paired'][comp]
        c=data['lesion_confirm']['fixed']['paired'][comp]
        n=data['round_holdout']['fixed']['paired'][comp]
        rows.append([NAMES[k],f"{v['dice']['difference']:+.4f}",f"{c['dice']['difference']:+.4f}"]+
            [f"{100*x['difference']:+.3f}" for x in (v['recall'],v['precision'],n['field_fpr'],n['vessel_fpr'])])
    return table('开关|44 张 Dice|40 张 Dice|44 张召回|44 张精确率|正常误报|血管误报',rows)
def shortlist():
    rows=[]
    for k in ['base','feedback','C','AC','BC','ABC']:
        m=[NAMES[k],cuts['calibrated'][k]]
        for role in ['fresh','lesion_confirm']:
            p=data[role]['calibrated']['stats'][k]
            m.extend([f"{p['dice']:.4f}",p['misses'],pct(p['recall'])])
        n=data['round_holdout']['calibrated']['stats'][k]
        rows.append(m+[pct(n['field_fpr']),pct(n['vessel_fpr'])])
    return table('方案|阈值|44 张 Dice|漏图|召回|40 张 Dice|漏图|召回|正常误报|血管区误报',rows)
def paired_table():
    rows=[]
    for key in ARMS+['C-average','AB-feedback','ABC-feedback']:
        ref=key if '-' in key else key+'-base'
        title=NAMES.get(key,{'C-average':'C 相对三路等权','AB-feedback':'AB 相对 4.2','ABC-feedback':'ABC 相对 4.2'}.get(key))
        row=[title]
        for role in ['fresh','lesion_confirm']:
            d=data[role]['fixed']['paired'][ref]['dice']
            row.extend([f"{d['difference']:+.4f}",f"{d['lower']:+.4f} 至 {d['upper']:+.4f}",f"{d['higher']} / {d['ties']} / {d['lower_count']}"])
        rows.append(row)
    return table('方案|44 张差值|95% 区间|升 / 平 / 降|40 张差值|95% 区间|升 / 平 / 降',rows)
def normal():
    rows=[]
    for k in METHODS:
        n=data['round_holdout']['fixed']['stats'][k]
        v=data['fresh']['fixed']['stats'][k]
        rows.append([NAMES[k]]+[f"{100*n[m]:.3f}%" for m in ['field_fpr','vessel_fpr','repair_fpr','disc_fpr','rim_fpr']]+[pct(v['vessel_recall']),pct(v['repair_recall'])])
    return table('方案|整体误报|血管误报|修复区误报|视盘误报|边缘误报|血管区召回|修复区召回',rows)
def micro():
    s=get(RESULT/'micro.json')
    rows=[]
    for k in METHODS:
        row=[NAMES[k]]
        for role in ['fresh','lesion_confirm']:
            v=s[role]['stats'][k]
            row.extend([f"{v['peak']:.4f}",v['fixed']['any_hit'],v['calibrated']['any_hit']])
        rows.append(row)
    return table('方案|44 张峰值|固定命中|校准命中|40 张峰值|固定命中|校准命中',rows)
def trust():
    rows=[]
    for role,key,label in [('fresh','field','44 张视野'),('fresh','label','44 张病灶标注内'),('fresh','new','44 张反馈新增区域'),('round_holdout','field','32 张正常视野'),('round_holdout','vessel','正常图血管区'),('round_holdout','repair','正常图修复区')]:
        v=data[role]['trust'][key]
        rows.append([label]+[pct(v[k]) for k in ['trust_raw','trust_first','trust_second','effective_second']])
    return table('区域|C 的原图权重|C 的首次权重|C 的反馈权重|ABC 的反馈权重',rows)
def gallery():
    out=[]
    for rec in get(T/'gallery/index.json'):
        d='gallery/'+str(rec['folder'])+'/'
        def fig(k,title):
            info=''
            if k in rec['stats']:
                s=rec['stats'][k]
                info=f"Dice {s['dice']:.4f}" if 'dice' in s else '误报 '+pct(s['field_fpr'])
            return f'<figure><a href="{d+k}_full.png"><img loading="lazy" src="{d+k}.png" alt="{title}"></a><figcaption>{title}<br>{info}</figcaption></figure>'
        labels=[('input','原图'),('base','960 版'),('feedback','4.2 版'),('A','A'),('B','B'),('C','C'),('AB','AB'),('ABC','ABC')]
        maps=[('vessel_factor','血管保护系数'),('agreement_factor','一致性系数'),('trust_raw','原图权重'),('trust_first','首次权重'),('trust_second','反馈权重'),('effective_second','ABC 反馈权重')]
        out.append(f"<h3>{rec['title']}　{rec['id']}</h3><div class='gallery'>"+''.join(fig(*pair) for pair in labels)+'</div><details><summary>查看同一位置的权重图</summary><div class="gallery">'+''.join(fig(*pair) for pair in maps)+'</div></details>')
    return ''.join(out)
def render():
    global data,cuts
    data=get(RESULT/'summary.json')
    cuts=get(RESULT/'selection.json')['cuts']
    msg=html.escape((T/'findings.txt').read_text(encoding='utf8'))
    doc=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>4.3 · 怎样控制双向反馈的误报</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#eff4f5;color:#183849;font:16px/1.75 "Microsoft YaHei",sans-serif}}
main{{max-width:1260px;margin:auto;padding:18px}}section,header{{background:white;border-radius:16px;margin:16px 0;padding:24px}}
header{{background:#102f46;color:white}}a{{color:#066a65;text-underline-offset:4px}}header a{{color:#8de5d4}}h1,h2,p{{margin:0 0 14px}}h1{{font-size:clamp(24px,3vw,36px)}}h2{{font-size:22px}}h3{{font-size:17px}}
.scroll{{overflow:auto;margin:10px 0 20px}}table{{width:100%;border-collapse:collapse;font:14px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;white-space:nowrap}}th,td{{text-align:right;padding:9px;border-bottom:1px solid #e1edef}}th{{background:#e6f1f3}}td:first-child,th:first-child{{text-align:left;font-weight:bold;position:sticky;left:0;background:#edf6f6}}tr:hover td{{background:#e9f6eb}}summary{{cursor:pointer;color:#08665b;font-weight:bold;padding:8px}}
.gallery{{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:8px}}figure{{margin:0;text-align:center}}figcaption{{font-size:13px}}img{{width:100%;aspect-ratio:1;object-fit:contain;background:black;image-rendering:pixelated}}small{{color:#456579}}@media(max-width:900px){{.gallery{{grid-template-columns:repeat(4,minmax(0,1fr))}}main,section,header{{padding:12px}}}}
</style><main>
<header>数字图像处理 · 第四阶段　/　2026.12.13<h1>哪里值得相信第二轮检测</h1>
<p>{msg}</p><a href="#results">八组开关</a>　<a href="#effect">贡献</a>　<a href="#fpr">血管误报</a>　<a href="#control">阈值复核</a>　<a href="#gallery">逐图比较</a>　<a href="README.md">复现</a></header>
<section><h2>三项改动控制同一组预测</h2>
<p><b>A　血管保护</b>　在血管、填充区域和周围像素上，减少第二轮预测的影响，把权重交还首次检测。</p>
<p><b>B　重建一致性</b>　两轮背景变化太大，或第二轮分数突然升高且其他两路不支持时，降低第二轮权重。</p>
<p><b>C　网络学习权重</b>　用 299 张训练图的三折留出预测训练小型卷积网络。每个像素分别估计原图、首次 PCA 引导和反馈后检测的权重。开关关闭时直接采用 4.2 的双路反馈。</p>
<small>全程固定 PCA 背景和各路 U-Net 输出。A、B、C 在最终逐像素融合时生效。三项同时关闭为 4.2 双路反馈。另列 960 原版、等权平均和仅原图三个参考结果。</small></section>
<section><h2>实际选用时　·　按开发集选阈值</h2>{shortlist()}
<p>ABC 的开发集 Dice 最高，适合作为后续候选。44 张图中有 32 张相对 960 原版提高、7 张下降、5 张不变。40 张图中有 27 张提高、10 张下降、3 张不变。两组数据都在过去实验中使用过。</p>
<p>仍需注意与血管重叠的病灶。ABC 采用 0.675 后，44 张图中这一部分标注的召回率为 3.29%，960 原版为 4.42%。保护血管会压低部分真实病灶的分数。</p></section>
<section id="results"><h2>主对照　·　44 张 DDR 验证图</h2>{score('fresh')}
<p>固定阈值 0.70。Dice 衡量区域重合。召回表示找回了多少标注，精确率表示标出的区域里有多少正确。微动脉瘤和出血列是全部候选对该类标注的像素召回。漏图指没有命中任何标注像素。覆盖≥10% 统计至少命中一成标注的照片数。正常误报来自另 32 张正常图。</p>
<h2>复核　·　40 张原确认图</h2>{score('lesion_confirm')}
<details><summary>80 张开发图及原 120 张</summary>80 张开发图{score('lesion_dev')}原 120 张，包含开发图{score('previous120')}</details></section>
<section id="effect"><h2>每一个方向的平均贡献</h2>
<p>对每张照片分别切换 A、B、C，对另外两项的四种状态取平均。例如 A 比较 A 与 4.2、AB 与 B、AC 与 C、ABC 与 BC。前两列为 Dice 绝对变化。后四列为百分点，召回和精确率基于 44 张，误报基于另 32 张。</p>{effects()}
<h2>相对 960 原版的差值</h2>{paired_table()}
<small>最后三行单独注明比较对象。按照片配对重采样 10,000 次。区间跨零时方向仍存在不确定性，未考虑多次比较或训练随机性。</small></section>
<section id="fpr"><h2>减少血管误报，是否也漏掉真病灶</h2>
<p>前五个误报指标在 32 张正常图上计算。最后两列以 44 张验证图中落入相应区域的病灶标注为分母，仅在分母非空的照片上取平均。区域可重叠，不能相加。</p>{normal()}
<h2>网络如何分配权重</h2>{trust()}<small>前三列是 C 的三路权重。最后一列为再加 A、B 后反馈实际保留的权重。反馈新增区域指反馈版超过 0.70 且首次检测未过阈值的像素。</small>
<h2>最小微动脉瘤复查</h2><p>沿用 4.1 原图坐标下的 494 和 360 个小连通区域。峰值为区域内最高响应。命中数指至少覆盖 1 像素的区域数。加权无法在三路分数全部过低时凭空产生高响应。</p>{micro()}</section>
<section id="control"><h2>控制阈值影响</h2><p>仅在原 80 张开发图上设置阈值。匹配误报时，以 960 原版的非病灶像素误报率为目标，其他数据上的误报水平仍可能不同。</p>
<details open><summary>匹配开发集误报率</summary>44 张验证图{score('fresh','matched')}40 张确认图{score('lesion_confirm','matched')}</details>
<details><summary>逐方案按开发集 Dice 选阈值</summary>44 张验证图{score('fresh','calibrated')}40 张确认图{score('lesion_confirm','calibrated')}</details></section>
<section id="gallery"><h2>同一局部，逐项比较</h2><p>取验证图中三项合用相对 960 改善、下降最明显的样例，另列两张正常图。青绿为漏标，橙色为误报，白色为命中。权重图越亮表示保留比例越高。每列为同一 128×128 局部，下方为全图分数，点击可看全图。</p>{gallery()}</section>
<section><h2>文件与实验边界</h2><p>两批评估照片均在以往实验中看过，未用于本轮训练或选阈值。没有启用官方测试集，未证明患者级独立。上游模型及默认入口均保留。</p>
<a href="results/per_photo.csv">逐图数据</a>　<a href="results/summary.json">分组统计</a>　<a href="results/selection.json">阈值</a>　<a href="results/micro.json">微小标注</a>　<a href="verification.json">核验</a>　<a href="run_image.py">单图入口</a>　<a href="../feedback/index.html">4.2 报告</a>　<a href="../../项目总览.html">项目总览</a></section></main></html>"""
    missing=[p for p in re.findall(r'(?:href|src)="([^"]+)"',doc) if not p.startswith('#') and not (T/p).is_file()]
    assert not missing,missing
    (T/'index.html').write_text(doc,encoding='utf8')
    print('Report links OK')
if __name__=='__main__':render()
