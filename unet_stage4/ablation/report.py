"""Local interactive report. Read only verified score files."""
from factorial import *
import json
from html import escape
from review import VIEWS
names=dict(zip(VIEWS,['原融合版','A 暗色专网','B 小暗点','C 读入 PCA','A + B','A + C','B + C','A + B + C','原版 + 限量补点','C + 限量补点']))
def rate(x):return f'{x*100:.2f}%'
def table(header,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in header.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def result(role,keys):
    data=all_scores[role]
    normal=all_scores['round_holdout']['stats']
    rows=[]
    for k in keys:
        z=data['stats'][k]
        rows.append([names[k],f"{z['dice']:.4f}",rate(z['recall']),rate(z['precision']),z['misses'],z['covered10'],rate(z['MA_recall']),rate(z['HE_recall']),rate(normal[k]['field_fpr'])])
    return table('方法|Dice ↑|召回 ↑|精确率 ↑|漏图 ↓|覆盖≥10% ↑|微动脉瘤 ↑|出血 ↑|正常误报 ↓',rows)
def deltas():
    items=[]
    for k in VIEWS[1:]:
        v=all_scores['fresh']['stats'][k]['interval']
        c=all_scores['lesion_confirm']['stats'][k]['interval']
        items.append([names[k],f"{v['difference']:+.4f}",f"{v['lower']:+.4f} 至 {v['upper']:+.4f}",f"{v['higher']} / {v['ties']} / {v['lower_count']}",f"{c['difference']:+.4f}",f"{c['lower']:+.4f} 至 {c['upper']:+.4f}"])
    return table('对比原融合版|44 张差值|95% 区间|改善 / 持平 / 下降|40 张差值|95% 区间',items)
def marginal():
    rows=[]
    for k in 'ABC':
        def metrics(role):return effects[role]['paired']['mean_'+k]['metrics']
        d=metrics('fresh')
        v=d['dice']
        rows.append([names[k],f"{v['difference']:+.4f}",f"{v['lower']:+.4f} 至 {v['upper']:+.4f}",f"{metrics('lesion_confirm')['dice']['difference']:+.4f}",f"{100*d['recall']['difference']:+.2f}",f"{100*d['precision']['difference']:+.2f}",f"{100*metrics('round_holdout')['field_fpr']['difference']:+.3f}"])
    return table('加入的方向|44 张 Dice|95% 区间|40 张 Dice|召回变化|精确率变化|正常误报变化',rows)
def extra():
    rows=[]
    for k,n in [('raw5','原 U-Net 单独使用'),('raw12','12 通道 U-Net 单独使用'),('base','原融合版'),('C_fixed','C 沿用 0.475'),('C','C 用开发阈值'),('AB_check','A 直接补，B 要求 A 弱支持'),('ABC_check','C 加上一行的补点规则')]:
        z=summary['fresh']['stats'][k]
        rows.append([n,f"{z['dice']:.4f}",rate(z['recall']),rate(z['precision']),z['misses'],f"{summary['lesion_confirm']['stats'][k]['dice']:.4f}",rate(summary['round_holdout']['stats'][k]['field_fpr'])])
    return table('辅助诊断|44 张 Dice|召回|精确率|漏图|40 张 Dice|正常误报',rows)
def input_only():
    z=get(ROOT/'single_pca/summary.json')
    rows=[]
    for k,n in [('base','原融合版'),('raw5','原网络 · 0.725'),('raw12_fixed','读入 PCA · 0.725'),('raw12','读入 PCA · 0.700'),('input_A','读入 PCA + A'),('input_B','读入 PCA + B'),('input_AB','读入 PCA + A + B'),('input_limited','读入 PCA + 限量补点'),('C','读入 PCA + 输出再融合 40%')]:
        s=z['fresh']['stats'][k]
        c=z['lesion_confirm']['stats'][k]
        rows.append([n,f"{s['dice']:.4f}",s['misses'],rate(s['recall']),rate(s['precision']),rate(s['MA_recall']),rate(s['HE_recall']),f"{c['dice']:.4f}",c['misses'],rate(z['round_holdout']['stats'][k]['field_fpr'])])
    return table('方法|44 张 Dice|漏图|召回|精确率|微动脉瘤|出血|40 张 Dice|漏图|正常误报',rows)
def panel():
    rows=[]
    for v in photos:
        rid=v['id']
        def draw(k):
            s=v['stats'][k]
            return f"""<td><img alt="{names[k]} 局部" src="gallery/{rid}/{k}.png"><small>{s['tp']} / {v['pixels']} · 误报 {s['fp']}</small></td>"""
        rows.append(f"""<tr><td>{rid[4:]}<small>{v['types']} · {v['pixels']} 像素</small></td><td><img alt="局部" src="../gallery/{rid}/crop.png"></td>"""+''.join(draw(k) for k in ['base','raw12','input_limited','B','C','ABC'])+'</tr>')
    return '<div class="scroll gallery"><table><thead><tr>'+''.join('<th>'+s+'</th>' for s in ['编号','原图','原融合版','仅输入 PCA','输入 + 限量补点','B','C','ABC'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
def main():
    global all_scores,summary,effects,photos
    all_scores=get(P/'comparison.json')
    summary=get(P/'summary.json')
    effects=get(P/'contrast.json')
    photos=get(ROOT/'gallery/index.json')
    names.update(raw12='读入 PCA',input_limited='读入 PCA 加限量补点')
    cfg=config()
    rule=get(ROOT/'agreement/selection.json')
    v=all_scores['fresh']['stats']
    peak=max(ARMS,key=lambda k:v[k]['dice'])
    text=(ROOT/'findings.txt').read_text(encoding='utf8').strip()
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第四阶段 · 三项改动的独立与组合效果</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f1f4f5;color:#193147;font:16px/1.7 "Microsoft YaHei",sans-serif}}main{{max-width:1290px;margin:auto;padding:22px}}section,header{{background:white;border-radius:16px;margin:18px 0;padding:24px}}header{{background:#112e42;color:white}}header a{{color:#85e6d7}}a{{color:#086768;text-underline-offset:4px}}h1,h2,p{{margin:0 0 14px}}h2{{font-size:22px}}h1{{font-size:clamp(24px,3vw,34px)}}.scroll{{overflow:auto;margin:12px 0}}table{{font-variant-numeric:tabular-nums;width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}}th,td{{padding:9px;text-align:right;border-bottom:1px solid #e4ecee}}th{{color:#305b67;background:#e7f2f3}}td:first-child,th:first-child{{text-align:left;position:sticky;left:0;background:#f5f9f9;font-weight:bold}}tbody tr:hover td{{background:#e7f5ed}}small{{display:block;font-size:12px;color:#51697b;font-weight:400}}img{{width:128px;image-rendering:pixelated}}.gallery{{max-height:680px}}.gallery th{{position:sticky;top:0;z-index:1}}.gallery td{{text-align:center}}.gallery th:first-child{{z-index:2}}summary{{cursor:pointer;padding:10px;color:#00685b;font-weight:bold}}.mark{{border-left:4px solid #12897b;background:#edf8f5;padding:15px}}@media(max-width:650px){{main,section,header{{padding:12px}}}}
</style><main>
<header><div>数字图像处理　/　第四阶段　/　2026.12.13</div><h1>补回暗色病灶，还要看多标了多少</h1>
<p>{escape(text)}</p><a href="#compare">八组对照</a>　<a href="#limited">限量补点</a>　<a href="#images">原来漏掉的 10 张</a>　<a href="#effect">贡献与不确定性</a>　<a href="README.md">复现</a></header>
<section><h2>三项改动分别做了什么</h2>
<p><b>A　暗色专网</b>　多抽取微动脉瘤与出血附近的图块，专门训练第二个 U-Net。分数超过 {cfg['A']} 时补入。</p>
<p><b>B　小暗点</b>　沿用第三阶段对细小暗点的判断。要求局部中心偏暗、多个方向支持，并有 PCA 差异。超过 {cfg['B']:.5f} 时补入。</p>
<p><b>C　让网络读入 PCA</b>　把估计背景、带正负号的颜色差和 PCA 响应一起交给 U-Net。用它替换原网络，同时保留输出端的 40% PCA 权重。融合阈值由 0.475 改为 {cfg['C']}。</p>
<small>原版为 299 张训练的 U-Net 与 PCA 评分融合。主表内 A 和 B 各自追加候选，AB 表示取并集。所有网络都用相同的 299 张训练图，均训练 1,600 步。第一到第三阶段保持原样。</small></section>
<section><h2>关键发现　·　PCA 放在输入端就够了吗</h2>
<p>主表中的 C 保留了旧的输出融合，方便控制变量。另看原先就安排的独立网络对比，五通道与十二通道的 Dice 分别为 0.1858 和 0.2794。接着补做相同阈值与去掉末端融合的各项组合，不重新选择任何阈值。</p>
{input_only()}
<p class="mark">按平均 Dice，优先考虑仅在输入端使用 PCA 的 raw12。相对原融合版，44 张中 27 张改善、10 张下降、7 张持平。平均差值的 95% 配对区间为 +0.0128 至 +0.0683。40 张上区间为 −0.0133 至 +0.0544，仍有不确定性。</p>
<p>若优先减少完全漏检，可查看 input_limited。每张图只允许少量经 A 与 B 同时确认的点加入。表中召回、精确率、微动脉瘤和出血均来自 44 张，正常误报来自另 32 张正常图。<a href="single_pca/summary.json">完整统计</a> · <a href="single_pca/per_photo.csv">逐图结果</a></p></section>
<section id="compare"><h2>八组对照　·　44 张 DDR 验证图</h2>{result('fresh',ARMS)}
<p>Dice 衡量候选区域与人工标注的重合程度。精确率看标出的像素有多少正确，召回看标注像素找回了多少。漏图指整张图没有命中任何标注像素。覆盖≥10% 计数可排除只擦到极少标注的情况，属于辅助观察。</p>
<small>分类型召回统计所有候选对该类标注的覆盖，不代表正确分类。微动脉瘤与出血分别在 {all_scores['fresh']['counts']['MA_recall']} 张和 {all_scores['fresh']['counts']['HE_recall']} 张有该类标注的照片上取均值。正常误报为另 32 张 RFMiD 正常图中，候选占视野的平均面积比例。</small>
<h2>复核　·　40 张原确认图</h2>{result('lesion_confirm',ARMS)}
<details><summary>查看 80 张开发图及包含它们的原 120 张</summary>80 张开发图{result('lesion_dev',ARMS)}原 120 张，含阈值选择图{result('previous120',ARMS)}</details></section>
<section id="limited"><h2>探索性追加试验　·　两条分支都同意才补</h2>
<p>看过 A 和 B 的结果后追加。对每个像素同时要求 A 超过 {rule['level']}、B 超过 {rule['B']:.5f}，按两者分数乘积从高到低取点。每张图最多补视野的 {rate(rule['cap'])}。阈值和上限用 80 张开发图选择。</p>
<b>44 张验证图</b>{result('fresh',['base','AB','base_limited','C','ABC','C_limited'])}
<b>40 张确认图</b>{result('lesion_confirm',['base','AB','base_limited','C','ABC','C_limited'])}
<p class="mark">B 单独加回了原来漏掉的 10 张，其中 5 张覆盖至少一成标注，2 张仅命中一个像素。原版加限量补点后找回 {v['base_limited']['recovered']} 张，其中 {v['base_limited']['rescued10']} 张覆盖至少一成。C 加限量补点找回 {v['C_limited']['recovered']} 张，另新增漏图 {v['C_limited']['lost']} 张。</p></section>
<section id="images"><h2>原融合版完全漏掉的 10 张图</h2>
<p>以每张图最大连通标注区域为中心截取 128 × 128 局部。<b style="color:#078575">青绿为漏标</b>，<b style="color:#bb4a13">橙色为误报</b>，白色为命中。下方显示整图命中像素 / 标注像素和误报像素，局部以外的候选也计入统计。</p>{panel()}</section>
<section id="effect"><h2>每个方向平均带来多少变化</h2>
<p>每个方向有四次开关比较。例如 A 对原版、AB 对 B、AC 对 C、ABC 对 BC。先在同一张照片上计算这四次差值的平均，再跨照片取均值。召回、精确率和误报的变化单位均为百分点。</p>{marginal()}
<h2>单独与原版配对比较</h2>{deltas()}
<small>按照片配对重采样 10,000 次。区间跨零时，当前样本不能明确区分优劣。区间未包含重新训练、选择阈值和同时比较多种方案的影响。</small>
<details open><summary>拆开看 C 的输入和阈值</summary>{extra()}<small>原网络单独使用的阈值为 0.725，新网络为 {cfg['raw12']}。另列沿用原融合阈值的 C，便于判断调阈值的贡献。弱支持指 B 的候选需通过 A 阈值的一半，A 高分点仍独立保留。</small></details></section>
<section><h2>实验边界与文件</h2><p>本轮沿用前一轮数据拆分。两组验证照片以前都看过，未参与本轮网络训练与阈值选择。没有启用官方测试集，也不能证明患者级独立。分数仅用于课程算法比较。</p>
<a href="results/comparison.csv">汇总表</a>　<a href="results/combined_per_photo.csv">逐图统计</a>　<a href="results/contrast.json">配对统计</a>　<a href="verification.json">一致性核验</a>　<a href="run_image.py">单图入口</a>　<a href="../index.html">上轮报告</a>　<a href="../../项目总览.html">项目总览</a></section></main></html>"""
    (ROOT/'index.html').write_text(html,encoding='utf8')
if __name__=='__main__':main()
