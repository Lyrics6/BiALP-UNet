from assets import *
from detail import labels
import html,re,zipfile
from urllib.parse import unquote
def fmt(x):return f'{x*100:.2f}%'
def tab(head,rows):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h+'</th>'for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>'for v in row)+'</tr>'for row in rows)+'</tbody></table></div>'
def a(path,t):return f'<a href="{path}">{t}</a>'
def plate(name):return f'<a href="展示图/{name}.png"><img loading="lazy" src="展示图/{name}.jpg" alt="{name}"></a>'
def publish():
 assert len(list(A.glob('*_拓展.jpg')))==16
 rows=sorted([J(W/'逐图'/k/'scores.json')for k in match],key=lambda r:-r['dice'])
 best=rows[0]['image']; worst=rows[-1]['image']
 assert len(rows)==15
 for r in rows:
  b=W/'逐图'/r['image']
  pr=mask(b/'stage651_BCD.png');gt=mask(b/'annotation.png')
  assert abs(float(2*(pr&gt).sum()/(pr.sum()+gt.sum()))-r['dice'])<1.e-9
  assert r['source']==digest((b/'original.jpg').read_bytes())
  assert r['method']=='ensemble'
 sums=lambda k:sum(r[k] for r in rows)
 means=lambda k:sums(k)/len(rows)
 d=means('dice');rec=means('recall');prec=means('precision')
 hit=sums('hit');n=sums('blocks');s25=sums('covered25')
 print('overall',hit,n,s25,fmt(hit/n),fmt(s25/n),d,rec,prec,'best',best,rows[0]['dice'],'worst',worst,'mae',max(r['match_mae']for r in rows))
 v=C(W/'02_老师血管33张.csv')
 cases=C(W/'04_精选区域.csv')
 assert len(cases)==4
 cases.sort(key=lambda r:['HE','EX','SE','MA'].index(r['kind']))
 vb=[]
 for group in ('DRIVE','STARE','HRF'):
  groupdata=[r for r in v if r['dataset']==group]
  assert all(abs(float(t['dice'])-float(t['previous_dice']))<1e-6 for t in groupdata)
  vbest=max(groupdata,key=lambda t:float(t['dice']))
  vb.append([a('展示图/'+group+'_血管.png',group),len(groupdata),f"{st.mean(float(t['dice'])for t in groupdata):.4f}",vbest['id'],f"{float(vbest['dice']):.4f}"])
 print(vb)
 assert len(v)==33
 # Preserve the raw masks for every vessel test, including non-showcase examples.
 for folder in (D/'vessels').iterdir():
  if folder.is_dir():shutil.copytree(folder,W/'血管复核'/folder.name,dirs_exist_ok=True)
 shutil.copyfile('basic_v6/reference/reference.png',W/'参考图_DRIVE24.png')
 charts=[
 ('数据来源','数据来源','8 个数据库按照片归并，模型训练量按分支单列。'),
 ('IDRiD_020_基础','基础五项','按课程示例从参考图、原图双中心到血管填充完整讲一遍。'),
 ('IDRiD_081_纠偏','困难样本','大片亮斑下，黄斑定位误差从 330.32 px 降至 104.65 px。'),
 ('DRIVE_血管','血管复核','同屏看老师原图、人工血管与预测，图下列出整组均值。'),
 (best+'_拓展','整图检测','本次 15 张配对图中 Dice 最高。保留全图误报与漏检。')]
 charts.append(('视盘误报抑制','视盘保护','027、058、327 的原图与两版结果。全组盘内误报减少 74.43%，全图误报减少 4.31%。'))
 for t in cases:
  charts.append((t['image']+'_'+t['kind']+'_局部',labels[t['kind']],f"{t['image']} 的标注局部，精选区域 Dice {float(t['crop_Dice']):.4f}，整图 {float(t['image_Dice']):.4f}。"))
 charts.append((worst+'_拓展','误报复盘','本次整图 Dice 最低的案例。粉色显示新增复核负担。'))
 print(charts)
 lecture='''# 课堂展示顺序与讲解建议

基础五项与拓展检测都用老师提供的照片。模型为 6.5.1 B+C+D。在 6.5 均衡融合结果上，用 U-Net 找到视盘轮廓，结合边缘距离调整阈值，并保护已有证据。盘内误报由 285,823 降至 73,077 像素，减少 74.43%。全图误报减少 4.31%，全部原有病灶命中保留。

'''
 for i,(name,title,desc) in enumerate(charts,1):
  lecture+=f"{i}. [{title}](展示图/{name}.png)　{desc}\n"
 lecture+=f'''
## 成绩口径

- 基础定位复用已核验的 413 条全量结果并核对老师 ZIP 中的原始文件，按同一照片去重后 408 张。平均误差 16.16 和 28.37 px 属于 413 条记录。部分图用于定位开发，定位记录不等于独立测试。
- 重新计算血管子模块在老师提供的 20 张 DRIVE、4 张 STARE 和 9 张 HRF 留出原图上的结果，采用原切分和原图坐标。主流程还有出血保护与填充，未给保护后的掩膜套用这组分数。
- 16 张老师的 IDRiD 定位原图完整运行了基础任务、PCA 和 6.5.1。15 张有公开 IDRiD 分割标注的同照片配对，另 1 张 081 仅作困难样例。15 张全部计分，单图、局部和总体成绩分别报告。输入用老师的原始 JPG，公开标注只在预测完成后读取。配对限于已有 27 张病灶回查图和老师定位图之间的已知匹配。两版分辨率一致，逐通道平均绝对差最大 {max(r['match_mae']for r in rows):.2f}/255。老师的 IDRiD_327 和 IDRiD_028 文件相同，只用一次。
- 在 15 张配对图上，平均 Dice {d:.4f}，精确率 {fmt(prec)}，像素召回率 {fmt(rec)}。四类标注各自八连通分块，最终掩膜触及 {hit}/{n} 块，其中 {s25} 块至少覆盖 25%。跨类别只评估位置，没有验证分型准确率。位置命中只需 1 个像素。图像重复使用，属于回顾性课程演示。
- 另用老师的 54 对视盘原图及轮廓训练 6.5.1 的分割网络，15 张配对图的视盘分割 Dice 均值为 0.9623。外部病灶标注来自本地 IDRiD A. Segmentation。分割编号和定位编号独立，以配对表为准。局部图在预测结束后从同一批图中按重叠度、类型占比与可见面积筛选，裁剪位置见 04 表。
- 基础图青色圆圈代表预测点，黄色十字代表人工点。拓展的青色区域表示检测候选，像素对照中绿色、橙色和粉色分别表示命中、漏检和误报。PCA 热图展示第一轮估计的异常响应。实际输出为每张图目录下的 stage651_BCD.png。双中心保留原图坐标，背景及血管保留对齐坐标。
- 另一批 TJDR 训练集中筛选的 60 张结果可作补充。五折留出平均 Dice 为 0.4770，召回率 61.25%，命中 1887/2165。此结果已参与开发选型，不能替代本次老师图片的成绩。两组 DDR 的跨库误报较多，84 张组平均精确率 27.52%，另 20 张组 27.48%。

## 数据量

按有留痕的主要训练池、校准、回查和历史对照统计。8 库 3533 个不同文件，再合并已确认的 57 份重编码图，约 3476 张照片。初始去重也沿用 PALM 的解码像素去重记录。IDRiD 510 张定位图与 81 张分割图有 60 张匹配，其中 3 张字节完全相同，57 张重编码。另 21 张未确认同源，暂分计，仍可能有同照和同患者。照片归并明细和 SHA256 表随附。IDRiD 跨任务复核表里 same 为 0 时，仅记录最近候选，不能当作对应关系。

'''
 for g,num,use,note in datasets:lecture+=f'- {g}　{num} 张。{use}。{note}\n'
 lecture+='''

PCA 训练用 124 张正常眼底（IDRiD 62 + RFMiD 62），校准 64 张。DDR 299 张训练主分割网络。6.5 训练时每折基础组 299 + 48 = 347 张，扩充组 299 + 48 + 53 = 400 张。全项目照片数包含历史试验和数据池，不能写成最终网络的训练量。PALM 的 399 张指训练池，单个实验有放回采样。RFMiD 下载的 3200 张只有已进入主要实验清单的样本列入统计。未把下载未用的 ONHSD 计入八库。
'''
 (W/'展示说明.md').write_text(lecture,'utf8')
 css="""*{box-sizing:border-box}body{background:#eef3f4;color:#152e3c;margin:0;font:16px/1.78 'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}header{background:#0e202d;color:white;padding:26px 0}main,.head{width:min(1140px,95%);margin:auto}h1{margin:3px 0;font-size:clamp(25px,3.5vw,37px)}h2{font-size:23px;margin:0 0 9px}header a,header b{color:#84efd4}a{color:#036a6d;text-underline-offset:4px}nav,.strip{display:flex;flex-wrap:wrap;gap:12px 19px;align-items:center}section{background:white;border-radius:12px;margin:20px auto;padding:clamp(12px,3vw,27px)}p{margin:10px 0}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}.stats div{border-top:1px solid #39606a;padding-top:8px;color:#d5e3eb;font-size:14px}.stats b{font-size:26px;display:block}img{display:block;width:100%;border-radius:8px;margin:12px 0}button,select{background:#e8f1f3;border:1px solid #c5d7da;color:#183945;padding:6px 12px;font:inherit;border-radius:6px;margin:3px;cursor:pointer}button[aria-pressed=true]{background:#145960;color:white}small{color:#416271}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px}th,td{padding:9px 10px;text-align:left;border-bottom:1px solid #dae5e8;white-space:nowrap}th{background:#ecf5f5}tr:hover{background:#f2f8f8}details{margin-top:15px}summary{cursor:pointer;color:#155660}.hint{padding:12px 16px;background:#e8f5f1;border-left:4px solid #328980}.files a{display:inline-block;margin:4px 12px 4px 0}@media(max-width:670px){.stats{grid-template-columns:repeat(2,1fr)}button{font-size:14px}}"""
 htmltext=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
 <title>老师原图 · 从基础处理到病灶定位</title><style>{css}</style><header><div class="head"><b>数字图像处理　 /　 课程大作业二　 /　 6.5.1 B+C+D</b>
 <h1>老师的原图经过了哪些处理？</h1>
 <nav><a href="#gallery">精选演示</a><a href="#center">基础五项</a><a href="#seg">拓展结果</a><a href="#data">八库用量</a><a href="展示说明.md">说明与口径</a></nav>
 <div class="stats"><div>定位全量回查<b>413 条</b>去重 408 张</div><div>血管子模块<b>33 张</b>三个数据库的留出图</div><div>完整处理<b>16 张</b>15 张有病灶标注配对</div><div>配对组平均 Dice<b>{d:.4f}</b>平均像素召回率 {fmt(rec)}</div></div></div></header><main>
 <section id="gallery"><h2>精选演示</h2><p>主案例使用老师提供的原图。切换下方主题，点击大图可打开 2400 × 1350 的 PNG 原图。</p>'''
 htmltext+=''.join(f'<button id="b{i}" onclick="show({i})">{i+1}　{title}</button>'for i,(k,title,note)in enumerate(charts))
 htmltext+='''<a id="full"><img id="panel" alt="精选对照"></a><div class="strip"><button onclick="show(now-1)">上一张</button><button onclick="show(now+1)">下一张</button><span id="note"></span></div></section>'''
 htmltext+=f'''<section id="center"><h2>基础部分　·　五项任务</h2><p>413 条定位记录已按老师原图摘要核对。视盘和黄斑的平均误差为 16.16 px、28.37 px，分别有 413 条和 411 条满足误差 ≤5% FOV。部分图参与过训练或开发。{a('01_老师双中心413条.csv','全部坐标与误差')}</p><p>建议先看 {a('展示图/IDRiD_020_基础.png','020 的六图流程')} 和 {a('展示图/IDRiD_081_纠偏.png','081 的纠偏')}。青圈为预测点，黄十字为人工点。每张完整处理图还提供血管掩膜、修复掩膜及填充结果。</p>
 <p>血管分类器单独在原图坐标复算，逐图结果与交接记录一致。表中指标对应出血保护之前的血管分类器。点击数据库名看三图对照。</p>'''
 htmltext+=tab(['血管数据','留出图','平均 Dice','展示图号','展示 Dice'],vb)
 htmltext+='<p>'+a('02_老师血管33张.csv','血管逐图指标')+'　'+a('血管复核/','33 张预测与标注')+'</p></section>'
 htmltext+=f'''<section id="seg"><h2>拓展部分　·　同一照片的检测与核对</h2>
 <p>从老师的定位原图中选出与现有公开 IDRiD 病灶回查集配对的全部 15 张，用原始 JPG 完成 6.5.1 推理。分割编号单列，公开标注只在预测后读取。另选困难样本 081 展示纠偏，未纳入病灶评分。</p>
 <div class="hint">15 张的平均 Dice 为 {d:.4f}，像素召回率 {fmt(rec)}，精确率 {fmt(prec)}。命中 {hit}/{n} 块（{fmt(hit/n)}），覆盖至少四分之一的有 {s25} 块。历史回查图与中心数据有重叠，不能作为独立盲测。</div>
 <h3>视盘保护带来了什么变化？</h3><p>使用老师提供的 54 张原图及视盘轮廓训练小型 U-Net，结合距离阈值和已有病灶证据，减少视盘内误报。15 张配对图的视盘内误报从 285,823 降至 73,077 像素，减少 74.43%。全图误报减少 4.31%，病灶 Dice 从 0.4116 提升至 0.4183，保留了全部已命中的病灶像素。</p>{plate('视盘误报抑制')}
 <p>正式掩膜为 stage651_BCD.png。stage65_joint.png 和类型提示保留为上游对照。命中要求至少一个预测像素与标注相交。对照图上绿色表示命中，橙色表示漏检，粉色表示误报。四类局部示例按人工标注命名，系统以并集定位。点击原图编号可查看输入。</p>'''
 records=[]
 for r in rows+[J(W/'逐图/IDRiD_081/scores.json')]:
  k=r['image'];l='逐图/'+k+'/'
  records.append([a(l+'original.jpg',k),r['label'] or '未配对',a('展示图/'+k+'_基础.png','基础'),a('展示图/'+k+'_拓展.png','拓展'),a(l+'stage651_BCD.png','掩膜'),a(l,'逐步结果')]+([f"{r['dice']:.4f}",fmt(r['recall']),fmt(r['precision']),f"{r['hit']}/{r['blocks']}"]if r['label'] else ['—']*4))
 htmltext+=tab(['老师图号','病灶标注号','预处理','PCA 与检测','输出','目录','Dice','召回率','精确率','命中块'],records)
 htmltext+='<p>'+a('03_老师病灶15张.csv','整图评测明细')+'　'+a('04_精选区域.csv','局部裁剪位置')+'　'+a('05_视盘误报与整图对照.csv','视盘误报对照')+'</p></section>'
 htmltext+='''<section id="data"><h2>项目数据用量</h2><p>8 个数据库共约 3,476 张，涵盖训练池、历史对照、开发和评测。3,533 个不同源文件中再归并 57 份已确认的重编码图，仍有 21 张 IDRiD 分割照片未确认是否同源，暂独立计数。</p>'''+plate('数据来源')
 htmltext+='''<p>6.5.1 使用 IDRiD 的 54 张视盘标注训练轮廓网络。正常 PCA 用 124 张拟合，另 64 张校准。6.5 每折用 299 张 DDR 和 48 张 TJDR，扩充组再加 53 张已有 DDR 开发图，分别为 347 和 400 张。PALM 仅为双中心对照与混合实验。RFMiD 的 3,200 张下载量未直接计作使用量。</p>
 <p>外部补充实验单列。TJDR 的 60 张训练集精选图上，五折留出平均 Dice 为 0.4770，像素召回率 61.25%。DDR 两个回查组的精确率为 27.52% 和 27.48%，提示跨库误报仍较多。</p>
 <div class="files">'''+''.join(a(n,n[:-4])for n in ['00_数据库汇总.csv','数据库使用明细.csv','数据库照片归并.csv','IDRiD_跨任务复核.csv'])+'</div></section></main>'
 htmltext+='<script>const slides='+json.dumps(charts,ensure_ascii=False)+""";let now=1;function show(i){now=(i+slides.length)%slides.length;const [k,title,n]=slides[now],el=id=>document.getElementById(id);el('panel').src='展示图/'+k+'.jpg';el('panel').alt=title;el('full').href='展示图/'+k+'.png';el('note').textContent=n;slides.forEach((_,j)=>el('b'+j).setAttribute('aria-pressed',String(now===j)))}show(1);document.onkeydown=e=>{if(e.key==='ArrowLeft')show(now-1);if(e.key==='ArrowRight')show(now+1)}</script></html>"""
 (W/'index.html').write_text(htmltext,'utf8')
 for s in re.findall(r'(?:href|src)="([^"]+)"',htmltext):
  if not s.startswith('#'):assert (W/unquote(s)).exists(),s
 for s,t,note in charts:
  for suffix in ['png','jpg']:assert (A/(s+'.'+suffix)).is_file()
 def pack(file,entries):
  with zipfile.ZipFile(D/file,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
   for path,name in entries:z.write(path,name)
  with zipfile.ZipFile(D/file) as z:assert z.testzip() is None
  print(file,len(entries),round((D/file).stat().st_size/1e6,2))
 (W/'精选讲解.txt').write_text(re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',lecture),'utf-8-sig')
 pack('课堂精选_6.5.1.zip',[(A/(s+'.png'),f'{i:02}_{s}.png')for i,(s,t,z)in enumerate(charts,1)]+[(W/n,n) for n in ['00_数据库汇总.csv','03_老师病灶15张.csv','04_精选区域.csv','05_视盘误报与整图对照.csv']]+[(W/'精选讲解.txt','精选讲解.txt')])
 pack('老师原图结果_6.5.1.zip',[(p,p.relative_to(W).as_posix())for p in sorted(W.rglob('*')) if p.is_file() and ('_局部' not in p.stem or p.stem in {x[0] for x in charts})])
if __name__=='__main__':publish()
