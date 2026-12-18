from pathlib import Path
import json
H=Path(__file__).resolve().parent
def read(path):return json.loads((H/path).read_text(encoding="utf8"))
s=read('results/summary.json')
sep=read('separate/summary.json')
names=dict(base='原第三阶段',large='只保护大病灶',dark='只增强小暗点',both='两者合用')
def pct(x):return f'{x:.2%}'
def table(head,lines):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+k+'</th>' for k in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in lines)+'</tbody></table></div>'
def results(data):
    lines=[]
    for k,name in names.items():
        a=data['DDR']['stats'][k]
        normal=data['round_holdout']['stats'][k]
        lines.append([name,f"{a['dice']:.5f}",*[pct(a[t]) for t in ['recall','precision','large_recall','MA_recall','HE_recall']],a['zero_hits'],f"{normal['field_fpr']:.3%}"])
    return table('方案|Dice ↑|召回 ↑|精确率 ↑|大区域召回 ↑|微动脉瘤 ↑|出血 ↑|零命中 ↓|正常图误报 ↓',lines)
def groups():
    lines=[]
    for k,name in names.items():
        lines.append([name,*[f"{sep[part]['stats'][k]['dice']:.5f}" for part in ['lesion_dev','lesion_confirm','DDR']],*[pct(sep['DDR']['stats'][k][m]) for m in ['EX_recall','SE_recall']],f"{sep['round_holdout']['stats'][k]['disc_fpr']:.3%}"])
    return table('方案|80 张开发|40 张确认|120 张合计|硬性渗出召回|软性渗出召回|视盘附近误报',lines)
def tests():
    lines=[]
    for k,name in names.items():
        if k=='base':continue
        d=sep['DDR']['changes'][k]['dice']
        lo,hi=d['ci95']
        lines.append([name,f"{d['diff']:+.5f}",f"[{lo:+.5f}, {hi:+.5f}]",d['higher'],d['lower'],d['ties']])
    return table('相对原版|Dice 变化|95% 配对区间|提高|下降|持平',lines)
def gallery():
    out=''
    for r in read('gallery/list.json'):
        out+=f"""<h3>{r['label']}　<small>{r['id']}</small></h3><div class="grid">"""
        for k,name in names.items():
            img=f"gallery/{r['id']}/{k}.png"
            out+=f"""<figure><a href="{img}"><img loading="lazy" src="{img}" alt="{name}"></a><figcaption>{name}　{r['values'][k]:.3f}</figcaption></figure>"""
        out+='</div>'
    return out
def probe():
    lines=[]
    for k,m in s['probe'].items():
        lines.append([names[k],f"{m['clean_mae']:.3f}",*[pct((m['copied'][str(r)+'_bright']+m['copied'][str(r)+'_dark'])/2) for r in [2,5,12]]])
    return table('背景|正常图 RGB 平均绝对误差|半径 2 px|半径 5 px|半径 12 px',lines)
page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>第三阶段 · 两项改进的独立对照</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#eff4f6;color:#173447;font:16px/1.8 "Microsoft YaHei",sans-serif}}main{{max-width:1160px;margin:auto;padding:22px 16px}}header,section{{background:white;padding:22px 28px;margin:18px 0;border-radius:15px}}header{{background:#0c3446;color:#f7fcff}}header b,header small{{color:#a3efcf}}a{{color:#036385;margin-right:12px}}h1,h2,h3,p{{margin:8px 0 14px}}h1{{font-size:28px}}h2{{font-size:22px}}small,figcaption{{color:#486577;font-weight:400}}.scroll{{overflow:auto;margin:14px 0}}table{{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}td,th{{text-align:right;padding:9px;border-bottom:1px solid #dce6e9}}th,tbody tr:hover{{background:#edf6f6}}td:first-child,th:first-child{{text-align:left}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:25px}}figure{{margin:0;text-align:center}}figure a{{margin:0}}img{{width:100%;display:block;border-radius:6px}}@media(max-width:820px){{.grid{{grid-template-columns:repeat(2,1fr)}}section,header{{padding:14px}}h1{{font-size:22px}}}}
</style><main><nav><a href="../../项目总览.html">总览</a><a href="../index.html">原第三阶段</a><a href="#four">四组对照</a><a href="#test">其他阈值</a><a href="#pictures">逐图查看</a><a href="README.md">运行说明</a></nav>
<header><small>第三阶段　/　大病灶保护和小暗点增强　/　2026-12-13</small>
<h1>分开设阈值能找回更多病灶，正常图也会多报</h1>
<p>120 张 DDR 上，分开判断后合用的平均 Dice 从 <b>0.19539 提高到 0.20013</b>，原本零命中的 8 张中有 2 张出现重合。32 张正常图中，像素误报从 0.701% 升到 0.992%。保留原默认方案，另存高召回候选。</p>
<p>40 张原确认图上，只做大病灶保护的 Dice 最高，合用略低于原版。两项改进对总体 Dice 的优势还不确定。</p></header>
<section id="four"><h2>补充实验　暗点单独判断，再合并候选</h2>
<p>原评分先保留已有的候选，小暗点通道再补充漏掉的暗色区域。合用时先应用大病灶保护，再取两个掩膜的并集。此项是在看到统一阈值的取舍后追加的实验。</p>
{results(sep)}
<p>召回与精确率均按像素统计，零命中表示预测与标注没有一个像素重合。大区域指对齐画布上四类标注并集里，八邻域相连且面积至少 100 像素的区域，属于本次分析定义。81 张照片含大区域，101 张含微动脉瘤，94 张含出血。各项按有相应标注的图取平均。</p>
{groups()}{tests()}
<p>合用后在 DDR_007-2771-100 和 DDR_007-1774-100 上找回部分标注，没有产生新的零命中图。40 张原确认图仍有 2 张零命中。配对区间来自按图 10,000 次重采样。数据此前已在项目中使用，不能当作外部盲测。</p></section>
<section id="test"><h2>为什么要把暗点分开判断</h2>
<h3>首次对照　分数相加后，每组统一校准</h3>{results(s['main'])}
<p>两项合用时，校准阈值升至原来的 1.406 倍。微动脉瘤和出血召回提高，但硬性渗出召回从 34.65% 降至 21.42%。原有亮病灶因此更容易漏掉。</p>
<h3>固定原阈值，不再校准</h3>{results(s['fixed'])}
<p>合用可大幅减少零命中图，同时也会扩大误报。正常图的误报为候选像素占视野的比例，与整张照片是否误判是两件事。</p></section>
<section><h2>大斑块有没有被复制到背景里</h2>{probe()}
<p>在 32 张正常图上各加入三种大小、两种方向的亮暗变化，共 192 个模拟点。后三列为背景跟随输入变化的平均有符号比例，越接近零越好。大病灶保护降低了复制比例，也略微增加正常图重建误差。模拟结果不能代替真实标注。</p></section>
<section id="pictures"><h2>同一张图，看四种处理</h2><p>白色为命中，青色为未命中标注，橙色为多报。图下数值对应各组标题中的指标。样例取自 80 张开发图的极端变化，点击图片查看原尺寸。</p>{gallery()}</section>
<section><h2>复查与运行</h2><p>第一阶段采用全部融合，第二阶段和原第三阶段模型、空间噪声均不变。没有重新训练网络或增加训练图。081 单图入口与批量预测一致，六种输出都没有像素超过阈值。该图缺少本次病灶轮廓，不能判断漏检。</p>
<a href="separate/per_photo.csv">分开判断逐图数据</a><a href="results/per_photo.csv">原四组逐图数据</a><a href="verification.json">验证记录</a><a href="README.md">运行说明</a></section></main></html>"""
(H/'index.html').write_text(page,encoding='utf8')
