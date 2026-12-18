"""Build a local Chinese experiment report from the verified evaluation files."""
from acquire import *
s=get(H/'results/summary.json')
selection=get(H/'selection.json')
verify=get(H/'verification.json')
assert verify['frozen_pca_matches']
arms={'pca':'第三阶段 PCA','fit80':'U-Net · 80 张','fit_all':'U-Net · 299 张','fusion':'299 张版＋PCA'}
def pct(x):return f'{x:.2%}'
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+k+'</th>' for k in head.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def score(key):
    g=s[key]
    lines=[]
    for arm,name in arms.items():
        x=g['stats'][arm]
        lines.append([name,f"{x['dice']:.4f}",pct(x['recall']),pct(x['precision']),f"{x['ap']:.4f}",x['misses']])
    return table('方法|Dice ↑|召回率 ↑|精确率 ↑|平均精度 AP ↑|零命中图 ↓',lines)+f"<p>共 {g['n']} 张，画布内有标注的照片为 {g['positive']} 张。每张图单独评分，再对阳性照片取平均。</p>"
def paired():
    lines=[]
    for k,title in [('fit80-pca','80 张 U-Net 相对 PCA'),('fit_all-fit80','训练量从 80 增到 299 张'),('fusion-fit_all','给 299 张版增加 PCA'),('fit_all-pca','299 张 U-Net 相对 PCA')]:
        z=s['fresh']['comparisons'][k]['dice']
        lo,hi=z['ci95']
        lines.append([title,f"{z['diff']:+.4f}",f"[{lo:+.4f}, {hi:+.4f}]",z['higher'],z['lower'],z['ties']])
    return table('新增验证图的变化|Dice 平均变化|95% 区间|更高|更低|相同',lines)
def breakdown():
    lines=[]
    for k,name in arms.items():
        x=s['fresh']['stats'][k]
        lines.append([name,*[pct(x[tag+'_recall']) if tag+'_recall' in x else '无标注' for tag in CODES],f"{s['round_holdout']['stats'][k]['field_fpr']:.3%}"])
    return table('方法|微动脉瘤|出血|硬性渗出|软性渗出|正常图误报 ↓',lines)
def gallery():
    out=''
    for case in get(H/'gallery/index.json'):
        id=case['id']
        out+=f"<h3>{case['label']}　<small>{id}</small></h3><div class='grid'>"
        for k,name in dict(input='原图对齐后',gt='人工标注',**arms).items():
            img=f'gallery/{id}/{k}.png'
            assert (H/img).exists()
            score=f"　{case['scores'][k]:.3f}" if k in arms else ''
            out+=f'<figure><a href="{img}"><img loading="lazy" src="{img}" alt="{name}"></a><figcaption>{name}{score}</figcaption></figure>'
        out+='</div>'
    return out

def failures():
    missed=get(H/'gallery/misses.json')
    records=[]
    for r in sorted(missed,key=lambda x:-x['pixels']):
        pics=[]
        for name in ('crop','pca_crop','fusion_crop'):
            path=f"gallery/{r['id']}/{name}.png"
            assert (H/path).exists()
            pics.append(f'<a href="{path}"><img style="width:105px" loading="lazy" src="{path}" alt="{name}"></a>')
        records.append([r['id'],r['types'],r['pixels'],r['previous_hits'],*pics])
    return table('照片|标注类型|标注像素|PCA 命中像素|原图局部|PCA|融合',records)
best=max(arms,key=lambda k:s['fresh']['stats'][k]['dice'])
z=s['fresh']['stats'][best]
p=s['fresh']['stats']['pca']
a=s['fresh']['comparisons']['fit_all-fit80']['dice']
b=s['fresh']['comparisons']['fusion-fit_all']['dice']
def interpret(m):
    lo,hi=m['ci95']
    return '区间跨过零，现有结果不足以证明稳定优势' if lo<=0<=hi else ('本轮平均提高' if lo>0 else '本轮平均下降')
page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>第四阶段 · U-Net 与 PCA</title>
<style>
*{{box-sizing:border-box}}body{{background:#eef4f5;color:#1b3446;font:16px/1.75 "Microsoft YaHei",sans-serif;margin:0}} main{{max-width:1120px;margin:auto;padding:24px 16px}}section,header{{padding:24px 30px;background:white;border-radius:16px;margin:18px 0}}header{{background:#113749;color:#f4fbff}}h1,h2,h3{{margin:8px 0 13px;line-height:1.5}}h1{{font-size:28px}}h2{{font-size:22px}}p{{margin:10px 0}}header small,header strong{{color:#88e4c9}}a{{color:#006c80}}nav a{{margin-right:16px;white-space:nowrap}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;margin:14px 0;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}}td,th{{padding:10px;text-align:right;border-bottom:1px solid #dbe5e9}}th{{background:#eef5f6}}td:first-child,th:first-child{{text-align:left}}tr:hover{{background:#edf9f4}}.grid{{display:grid;gap:12px;grid-template-columns:repeat(3,1fr);margin:16px 0 28px}}figure{{margin:0;text-align:center}}img{{display:block;width:100%;border-radius:6px;background:black}}figcaption,small{{font-size:14px;color:#4c6576;font-weight:400}}summary{{cursor:pointer;font-weight:700}}@media(max-width:650px){{.grid{{grid-template-columns:repeat(2,1fr)}}section,header{{padding:16px}}h1{{font-size:23px}}}}</style><main>
<nav><a href="../项目总览.html">项目总览</a><a href="#fresh">新增验证图</a><a href="#history">历史对照</a><a href="#images">看图</a><a href="README.md">运行说明</a></nav>
<header><small>眼底图像处理　/　第四阶段　/　2026-12-13</small>
<h1>让网络直接学习病灶轮廓</h1>
<p>同一批新增 44 张验证图中，平均 Dice 最高的是 <strong>{arms[best]}，{z['dice']:.4f}</strong>。原第三阶段 PCA 为 {p['dice']:.4f}。这里只比较已固定的方案，没有用新增验证图调整权重和阈值。</p>
<p>第三阶段先估计正常背景，再分析实际图像与背景之间的差异。第四阶段的 U-Net 从未填充的原图学习病灶长什么样，输出后再用基础部分的坐标与 PCA 对齐。</p></header>
<section><h2>整体重合度提高，微小病灶仍容易漏掉</h2>
<p>融合后，新增验证图中完全未命中的图从 4 张增加到 10 张。微动脉瘤像素召回率从 8.33% 降至 1.67%。保留原 PCA 入口和各组预测。优先复查 <a href="#miss">这 10 张图</a>，再决定是否更换默认方案。</p></section>
<section id="fresh"><h2>新增 44 张 DDR 验证图</h2>{score('fresh')}
<p>Dice 表示预测和标注重合程度。召回率看标注像素找回多少，精确率看候选中有多少真的落在标注内。零命中图的预测和标注完全不重合。AP 衡量多个阈值下的区分能力。</p>
<h3>扩大训练量与融合各贡献多少</h3>{paired()}
<p>扩充训练量的平均差值为 {a['diff']:+.4f}，{interpret(a)}。加入 PCA 的平均差值为 {b['diff']:+.4f}，{interpret(b)}。区间按照片配对重采样 10,000 次计算，只反映本批照片的波动。</p>
<h3>不同病灶找回多少，正常图误报多少</h3>{breakdown()}
<p>前四列为新增验证图内的分类型像素召回率。按含该类标注的图像取平均，只要求覆盖标注，不检查类别是否正确。末列来自另 32 张 RFMiD 正常图，为误标像素占有效视野的比例。</p></section>
<section id="history"><h2>沿用原图的对照</h2><h3>40 张原确认图</h3>{score('lesion_confirm')}<h3>此前 120 张合计</h3>{score('previous120')}
<details><summary>80 张开发图与阈值</summary>{score('lesion_dev')}
<p>两个 U-Net 的阈值依次为 {selection['cutoffs']['fit80']:.3f}、{selection['cutoffs']['fit_all']:.3f}。融合时 PCA 在对数分数上的权重为 {pct(selection['weight'])}，最终阈值 {selection['cutoffs']['fusion']:.3f}。PCA 沿用响应比值大于 1 的原规则。</p></details>
<p>原 120 张没有用于 U-Net 权重训练，其中 80 张已用于选阈值。历史结果只用于同图比较。第三阶段使用原 detail 评分，未启用后续补充的高召回候选。</p></section>
<section id="images"><h2>在同一张图上比较</h2><p>青色为未命中标注，橙色为多报，白色为命中。图下数值为逐图 Dice。示例根据分数变化选择，点击可放大。</p>{gallery()}</section>
<section id="miss"><h2>融合后零命中的 10 张新增验证图</h2><p>其中 6 张原本被 PCA 部分命中。局部图展示最大标注区域附近的 128 × 128 像素，表格按全图统计。MA 为微动脉瘤，HE 为出血，EX 和 SE 分别为硬性与软性渗出。</p>{failures()}</section>
<section><h2>数据与复核</h2><p>新增训练候选 303 张，去除 4 张疑似重复照片，保留 299 张。小样本组使用其中的 80 张。两组均从头训练 1,600 步，每步 12 个局部样本。新验证图来自 DDR 的验证拆分，官方测试集未使用。缺少患者编号，不能保证患者级独立。同一数据来源的结果不能保证跨设备表现。</p>
<p>数据来自 Li 等的 OIA-DDR，Information Sciences 501 (2019), 511–522。非商业课程使用，保留 CC BY-NC-SA 4.0 许可与署名。</p>
<nav><a href="results/per_photo.csv">逐图结果</a><a href="results/summary.json">全部指标</a><a href="verification.json">核验记录</a><a href="README.md">运行与来源</a><a href="../adaptive_pca_3/index.html">第三阶段</a></nav>
</section></main></html>"""
(H/'index.html').write_text(page,encoding='utf-8')
print('Report',arms[best],z['dice'])
