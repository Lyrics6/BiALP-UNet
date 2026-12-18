from common import *
from html import escape
def table(cols,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def main():
    results=ROOT/'results'
    main=get(results/'summary.json')
    extra=get(results/'conservative.json')['summary']
    tests=get(results/'stress.json')['summary']
    verification=get(results/'verification.json')
    names=dict(pilot='原自适应 PCA',quality='只用第一阶段',robust='只用第二阶段',both='两阶段联合',safe='补充 · 保守版')
    def read_metric(part,k):
        if k=='safe':return extra[part]
        return main[part]['stats'][k]
    def pct(x):return f'{100*x:.3f}%'
    def measure(arm,k,metric):
        v=read_metric(arm,k)[metric]
        return f'{v:.4f}' if metric in ('ap','dice') else pct(v)
    score=table(['方法','80 张开发 Dice','40 张复查 Dice','复查 AP','复查精确率','复查召回率'],
        [[v,measure('lesion_dev',k,'dice')]+[measure('lesion_confirm',k,x) for x in ('dice','ap','precision','recall')] for k,v in names.items()])
    normal=table(['方法','视盘附近候选占比','整个视野候选占比','黄斑偏移引起变化','血管漏填引起变化','偏色引起变化'],
        [[v]+[measure('round_holdout',k,x) for x in ['disc_fpr','field_fpr']]+
        [pct(extra['round_holdout']['flips'][t] if k=='safe' else tests[t][k]['flips']) for t in ('fovea_5pct','missing_fill','channel_shift')] for k,v in names.items()])
    ctr=get(ROOT/'centers.json')
    rows=[]
    for label,key in [('老师 330 张','validation'),('另 83 张','development'),('去重后 408 张','unique')]:
        d=ctr['summary'][key]
        x=d['fovea']
        rows.append([label]+[' → '.join(f'{u:.2f}' for u in d[name]['mean']) for name in ('od','fovea')]+
            [x['flagged'],str(x['caught'])+' / '+str(x['large']),x['false_alerts']])
    centers_table=table(['样本','视盘平均误差 px','黄斑平均误差 px','黄斑提醒数','发现大偏差','额外提醒'],rows)
    image='examples/f2fbaa805adc2997'
    record=get(ROOT/image/'summary.json')
    def fig(src,title):
        return f'<figure><a href="{image}/{src}.png"><img src="{image}/{src}.png" alt="{title}"></a><figcaption>{title}</figcaption></figure>'
    counts=record['stats']['disc']
    pictures=fig('input','原始填充图')+fig('risk','基础误差风险')+fig('background','正常背景估计')
    for fn,title in [('pilot','原自适应 PCA'),('both','两阶段联合'),('conservative','保守版')]:
        pictures+=fig(fn,title+' · 视盘附近 '+str(counts[fn]['hits'])+' 个候选像素')
    paired=main['lesion_confirm']['pairs']['both-pilot']['dice']
    low,high=paired['ci95']
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>眼底图像 · 基础质量与背景估计</title>
<style>
body{{background:#eff4f5;color:#163447;font:16px/1.75 "Microsoft YaHei",sans-serif;margin:0}}main{{max-width:1160px;margin:24px auto;padding:0 16px}}
header,section{{border-radius:15px;background:white;margin:0 0 18px;padding:22px 28px}}header{{color:white;background:#113042}}
header small{{color:#8ae7d7}}h1,h2,p{{margin:.35em 0}}h1{{font-size:clamp(23px,4vw,34px)}}h2{{font-size:22px}}
b,strong,a{{color:#006e68}}small{{display:block;color:#52677a;font-size:14px}}.pics{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:12px 0}}
figure{{margin:0;background:#0b1b26;border-radius:10px;overflow:hidden;color:#edfbff}}figure img{{display:block;width:100%}}figcaption{{padding:6px 10px;font-size:14px}}
.scroll{{overflow-x:auto;margin:12px 0}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{white-space:nowrap;text-align:right;padding:8px 11px;border-bottom:1px solid #d9e6e9}}th:first-child,td:first-child{{text-align:left}}th{{background:#e3f2f2}}
tbody tr:nth-child(4){{color:#046861;font-weight:bold}}aside{{padding:10px 16px;background:#fff3dd;color:#734818;border-radius:6px;margin:12px 0}}
@media(max-width:680px){{.pics{{grid-template-columns:1fr}}header,section{{padding:14px}}}}
</style><main><header><small>数字图像处理大作业　/　阶段 1 ＋ 2　/　2026-12-13</small>
<h1>让 PCA 知道哪些输入可能有误</h1>
<p>先检查双中心、颜色和血管填充，再让可靠区域对正常背景估计贡献更多。保留原始差异图，方便找回被压低的可疑位置。</p>
<p>当前最可靠的改进是发现黄斑大偏差、减轻视盘附近过强的响应。血管漏填仍是明显弱点。</p></header>
<section><h2>01　先看老师的 081</h2><p>五次观察位置相近，但黄斑热图分散，系统触发复核。保留自动黄斑坐标，降低附近像素在拟合时的权重。黄斑约 330 像素的误差仍在。</p>
<div class="pics">{pictures}</div>
<small>点击图片可放大。第一排中图越亮，拟合时越少依赖该位置。第二排统一显示每种方法的分数与自身阈值之比，显示上限为 2 倍阈值。视盘附近取对齐画布上距目标视盘中心 36 像素以内的圆，未使用手画视盘边界。081 缺少本实验的病灶真值，亮点减少仅说明候选变少。</small>
<p><a href="{image}/disc_review.png">视盘附近的分歧区域</a>　<a href="{image}/summary.json">081 质量记录</a></p></section>
<section><h2>02　第一阶段能发现哪些错误</h2>{centers_table}
<p>超过图像有效视野直径 5% 记为大偏差。高风险点保留原坐标并提醒。其他点只允许向多视图中位数小幅移动。去重后发现的 5 张黄斑大偏差为 022、035、081、089、115。</p>
<small>老师 330 张中视盘大偏差为 0，误提醒 13 张。图片曾用于中心模型训练或历史评估。上述结果衡量历史照片回查表现，不能估计新图保证率。</small></section>
<section><h2>03　两阶段分别带来多少改善</h2>{score}
<p>复查组中，联合版相对原 PCA 在 {paired['improved']} / 40 张图上 Dice 提高，平均提升 {paired['diff']:.4f}，按照片配对重抽样的 95% 区间为 [{low:.4f}, {high:.4f}]。第二阶段贡献最大。第一阶段让联合版 AP 略升，Dice 略降。</p>
<p>Dice 评价圈出的区域与标注有多重合。AP 评价连续分数的排序，越高越好。精确率表示候选中多少像素确实被标注，召回率表示标注中找到了多少。</p>
<aside>40 张 DDR 复查图的视盘邻域里，3 张共有 73 个病灶标注像素。原 PCA 找到 4 个，联合版找到 0 个。保守版将 10 个标注像素留在额外复核图中，未计入检出。降低视盘响应也会漏掉附近的真实标注。</aside>
<small>本轮只对比 PCA 背景分支。已有三路融合在这 40 张上的历史 Dice 为 0.1530，仍保留为完整检测流程。保守版是看到第一轮局限后追加的探索，需用新图复验。</small></section>
<section><h2>04　输入有误时，判断会变多少</h2>{normal}
<p>取 32 张标为正常的 RFMiD 图片。前两列是正常图中被标成可疑的像素比例。后三列是改变输入后，判断翻转的像素比例。各列越低越好，同时要看上表召回率，避免只靠减少候选取得较低数值。</p>
<small>压力测试固定同一张图，分别让黄斑纵向偏移 5% 视野直径、撤销半幅血管填充、施加 RGB 通道偏移。几何组映回原画布后取共同内部区域，仍含重采样误差。模拟只覆盖这三种情形。</small></section>
<section><h2>05　实验边界与复核</h2>
<p>基础部分和完整检测权重保持原样。124 张正常图提供已有的全局与局部 PCA 以及新增的颜色参考。原有 64 张正常校准图均分两组，一组学习位置差异和中心稳定度，另一组确定各分支阈值。另用 32 张正常图检查误报。</p>
<p>80 张 DDR 开发图与 40 张前期已用过的复查图按同一视野评分，四类标注取并集。联合版在复查图的平均分析覆盖率超过 99.99%，只计对齐后仍可见的眼底。上述结果不构成独立盲测或临床诊断。</p>
<p><a href="results/per_photo.csv">逐图分数</a>　<a href="centers.csv">中心误差与复核名单</a>　<a href="results/stress.json">压力测试</a>　<a href="results/conservative.json">保守版明细</a>　<a href="results/verification.json">复核记录</a>　<a href="README.md">方法与使用说明</a></p></section></main></html>'''
    (ROOT/'index.html').write_text(html,encoding='utf8')
    with (ROOT/'centers.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['编号','组别','重复图片','视盘原误差','视盘修正后','黄斑原误差','黄斑修正后','视盘风险','黄斑风险','视盘提醒','黄斑提醒','黄斑原误差超过5%FOV'])
        for r in ctr['rows']:
            w.writerow([r['id'],r['split'],r['duplicate'],r['old'][0],r['new'][0],r['old'][1],r['new'][1],*r['risk'],
                      r['risk'][0]>=.5,r['risk'][1]>=.5,r['old'][1]>.05*r['diameter']])
if __name__=='__main__':main()
