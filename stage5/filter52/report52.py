"""Offline report built from the verified tables."""
from pathlib import Path
import json,hashlib
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/'results'/(name+'.json')).read_text(encoding='utf8'))
s=read('summary')
v=json.loads((D/'verification.json').read_text(encoding='utf8'))
assert v['summary']==hashlib.sha256((D/'results/summary.json').read_bytes()).hexdigest()
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in head.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{z}</td>' for z in row)+'</tr>' for row in rows)+'</tbody></table></div>'
names={'base':'4.5 ED','balanced':'折中版','AD_safe':'AD 保护版','ABD_safe':'ABD 保护版','ABCD_safe':'ABCD 保护版'}
def name(k):return names.get(k,k)
def stat(k,g='DDR'):return s[g]['stats'][k]
def ranking(arms):
    rows=[]
    for k in arms:
        pos=stat(k)
        z=pos['regions']
        n=stat(k,'round_holdout')['native']
        rows.append([name(k),*[f"{stat(k,g)['aligned']['dice']:.4f}" for g in ['fresh','lesion_confirm']],
             f"{n['components']:.2f}",f"{n['field_fpr']:.3%}",z['lost'],z['rescued'],z['hits'],z['covered25']])
    return table('方案 44张Dice 40张Dice 正常图区域数 正常图面积 新漏 补回 触及总数 覆盖≥25%',rows)
def metrics(arms):
    rows=[]
    for k in arms:
        z=stat(k)
        t=z['aligned']['total']
        vn=stat(k,'round_holdout')['aligned']['total']
        rows.append([name(k),*[f"{z['aligned'][m]:.2%}" for m in ['precision','recall','MA_recall','HE_recall']],
                    vn['center_fp'],vn['near_fp'],t['repair_tp'],z['tiny']['MA']['hits']])
    return table('方案 精确率 召回率 微动脉瘤召回 出血召回 黄斑误报 血管旁误报 填充区命中 微小MA/854',rows)
def impact():
    rows=[]
    for k in 'ABCD':
        def delta(g,m):return s[g]['effects']['mean_'+k][m]['difference']
        rows.append([k,*[f"{delta(g,'aligned_dice'):+.4f}" for g in ['fresh','lesion_confirm']],f"{delta('round_holdout','native_components'):+.2f}"])
    return table('增加的模块 44张Dice变化 40张Dice变化 正常图区域变化',rows)
def cases():
    text=''
    for i,r in enumerate(read('gallery')):
        text+=f"<h3>{r['title']}　{r['id']}</h3><div class='grid'>"
        for j,title in enumerate(['正常原图' if i<2 else '人工标注','4.5 ED',r['arm'],'折中版']):
            path=f'gallery/{i}_{j}.png'
            text+=f'<figure><a href="{path}"><img loading="lazy" src="{path}" alt="{title}"></a><figcaption>{title}</figcaption></figure>'
        text+='</div>'
    return text
def trade():
    rows=[]
    for k in ['A','B','C','D','AD','ABD','ABCD','ABCD_safe','balanced']:
        q=stat(k)['types']
        z=s['DDR']['effects'][k]['aligned_dice']
        rows.append([name(k)]+[str(q[t]['lost'])+' / '+str(q[t]['rescued']) for t in ['MA','HE','EX','SE']]+[f"{z['higher']} / {z['lower_count']} / {z['ties']}",f"{z['lower']:+.4f} 至 {z['upper']:+.4f}"])
    return table('方案 微动脉瘤 出血 硬性渗出 软性渗出 升/降/平 Dice差值95%区间',rows)
keys=['base','A','B','C','D','AD','ABD','ABCD','balanced']
html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>5.2　误报筛选与小病灶保护</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#edf3f4;color:#173342;font:16px/1.75 "Microsoft YaHei",sans-serif}}main{{max-width:1210px;margin:auto;padding:24px}}
section,header{{background:white;padding:22px 28px;margin-bottom:20px;border-radius:16px}}header{{background:#102e3e;color:white}}header b{{color:#73f2dc}}h1,h2,h3,p{{margin:8px 0 12px}}h1{{font-size:28px}}h2{{font-size:22px}}h3{{font-size:16px;margin-top:24px}}a,summary{{color:#00665a}}summary{{cursor:pointer}}header a{{color:#a7f2ec}}
table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:8px 10px;border-bottom:1px solid #def0ed;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#e7f6f3;color:#00574f}}tr:hover{{background:#f3f9fa}}.scroll{{overflow:auto}}.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}}figure{{margin:0;text-align:center}}img{{display:block;width:100%;border-radius:6px}}figcaption{{font-size:14px}}@media(max-width:680px){{main,header,section{{padding:11px}}.grid{{grid-template-columns:1fr 1fr}}}}
</style><main><header>数字图像处理　/　拓展任务　/　5.2
<h1>筛掉了多少误报，又误删了多少真病灶？</h1>
<p>开发图预选 AD。评估中 ABD 的 Dice 最高，正常图平均候选从 <b>27.03</b> 降到 <b>16.91</b> 个，但原本触及的 1,714 块标注中有 <b>142</b> 块变成零重叠。暂时保留 4.5 ED 默认设置。</p>
<a href="#main">四项主实验</a>　<a href="#safe">小区域保护</a>　<a href="#detail">分区与类型</a>　<a href="#gallery">原图复核</a>　<a href="#files">复现文件</a></header>
<section id="main"><h2>01　四个开关，16 组对照</h2>
<p>A 在黄斑中心附近检查弱响应。B 在血管旁筛掉细长或弱小碎片。C 根据填充前原图保护和补回血管内的候选。D 训练区域分类器，复核既有和新增候选。</p>
{ranking(v['frozen'])}
<p>Dice 是对齐画布上的逐图均值。正常图两列分别是 32 张正常原图上每图候选区域数和误报面积占视野比例。标注块四列在 84 张 DDR 原图上计算。新漏和补回分别表示相对 4.5 ED 从有重叠变为零重叠、从零重叠变为有重叠。只触及一个像素也算重叠。</p>
<h3>把每个开关加入其余八种配置，平均带来多少变化</h3>{impact()}
<p>分类器对 Dice 和误报数量的改善最大。C 单独补回 53 块标注，包含 31 块出血、19 块微动脉瘤和 3 块硬性渗出，同时增加误报。和 D 合用能减少新增误报，也会拦下一部分真实候选。</p></section>
<section id="safe"><h2>02　补充实验，降低小区域误删</h2>
{ranking(['base','AD','ABD','ABCD']+v['exploratory'])}
<p>以下做法是在看到首轮结果后增加的，仍需独立新图验证。保护版优先保留微小预测块。折中版根据大小和血管证据分配分类门槛，对新增块要求更严格。折中版在 84 张图中有 63 张 Dice 提升、9 张下降、12 张持平。</p>
<p>原本触及的 854 个微小微动脉瘤标注中的 374 个，经 ABD 后只剩 306 个。折中版触及 363 个，四项保护版为 374 个，但后者正常图区域数上升。下一轮应同时保留基准和这些对照。</p></section>
<section id="detail"><h2>03　误报位置与漏检类型</h2>{metrics(keys)}
<p>精确率和召回率在 84 张 DDR 图上逐图平均。黄斑误报、血管旁误报为 32 张正常图对应区域的对齐像素总数。黄斑取中心半径 15，血管旁取 5.1 的外侧邻带。填充区命中为 84 张图对应的真阳性像素总数，区域内共有 1,536 个标注像素。最后一列为原图微小微动脉瘤标注块的命中数。</p>
<h3>每种标注的新漏 / 补回</h3>{trade()}
<p>升、降、平比较 84 张图的 Dice。区间为按照片配对重采样一万次得到的差值区间，未校正多重比较。ED 检测四类标注并集，按类重合不代表输出了病种。</p></section>
<section id="gallery"><h2>04　查看同一位置的变化</h2><p>黄色表示人工标注，青色表示候选。优先选取变化明显的局部，不能代表所有照片。最后一例展示了四项合用误删小点、折中版保留的情况。</p>{cases()}</section>
<section id="files"><h2>05　实验边界与复现</h2>
<p>冻结 4.5 ED。80 张开发图沿用四折留出预测，每折 60 张学习区域分类器、20 张留出校准。开发集按两种坐标平均 Dice 选出 AD，约束的是被删除的重合预测区域，不能保证保留所有真实标注块。44 张和 40 张 DDR、32 张正常图未用于训练分类器。5.1 已看过这些评估图，并据此设计规则，结果不属于外部盲测。未启动 5.3。</p>
<a href="README.md">方法与单图命令</a>　<a href="results/summary.csv">汇总表</a>　<a href="results/photos.csv">逐图表</a>　<a href="results/lesions.csv">标注块对照</a>　<a href="results/selection.json">开发集选型</a>　<a href="results/summary.json">完整统计</a>　<a href="verification.json">一致性核验</a>　<a href="../error51/index.html">5.1 报告</a>　<a href="../../项目总览.html">项目总览</a></section></main></html>"""
(D/'index.html').write_text(html,encoding='utf8')
