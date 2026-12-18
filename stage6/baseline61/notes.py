"""Write a short audit note for the completed pre-training baseline."""
from evaluate import *
s=read(H/'summary.json')
v=read(H/'verified.json')
assert s['photos']==v['images']==60
lines=['# 6.1　TJDR 大病灶增训前基线','',
'[打开逐块复核页面](index.html) · [60 张照片](photos.csv) · [100 个标注块](lesions.csv) · [汇总](summary.json) · [独立复算](verified.json)','',
'60 张照片均来自 TJDR 训练集，按已知标注尺寸筛选。输入分辨率为 3912 × 3912 的有 17 张，2048 × 2048 的有 43 张。推理使用原图及冻结的 5.6 balanced_ML，未增训、未调整阈值、未读取 TJDR 测试集。该批图适合研究大病灶，不能代表 TJDR 全集或视为后续增训的独立测试集。','',
f"四类病灶合并后，逐图平均 Dice 为 {s['dice']:.4f}，平均精确率为 {s['precision']:.2%}，平均召回率为 {s['recall']:.2%}。有 {s['zero_overlap']} 张整图与标注无交集。两类大病灶合计占四类标注所有漏检像素的 {s['large_fn_share']:.2%}。",'',
'## 按人工标注类型统计','',
'每类标注单独按八连通划块。等效直径按 2 × √(面积 / π) × 960 / 图像长边计算，大于 50 px 算大病灶。在原图上与预测有至少一个像素重合算触及。5.6 输出合并掩膜，这些数据只评估定位与覆盖。','',
'| 类别 | 图片 | 块 | 完全漏检 | 命中但不足 10% | 覆盖 ≥25% | 覆盖 ≥50% | 面积覆盖 | 每块中位数 |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,name,tag in [('HE','大出血','large'),('SE','大软性渗出','large'),('HE','大出血中低对比度组','low6'),('HE','出血中面积达到 7023 组','ge7023')]:
    a=s[k][tag]
    lines.append(f"| {name} | {a['photos']} | {a['n']} | {a['missed']} | {a['tiny_overlap']} | {a['ge25']} | {a['ge50']} | {a['coverage']:.2%} | {a['median']:.2%} |")
lines+=['','后两行是大出血的子集。DDR_007-7023-400 第 11 块出血的等效直径为 89.09 px，绿色通道中位数差绝对值为 6。低对比度组使用差值 ≤6，环带宽度、掩膜排除方法按[原图配对脚本](../../large_lesion_study/tjdr/pair.py)。这 60 张中没有同时达到参照面积且差值 ≤6 的出血块。','',
'面积覆盖率将命中像素求和后除以对应标注像素总和。像素加权会让分辨率高的图占更大比重。下表另外将同一张照片中同类大病灶合并后先算覆盖率，再对含该类大病灶的照片等权平均。分辨率归一化一列将每个标注像素按长边平方倒数加权。','',
'| 类别 | 每图等权覆盖 | 分辨率归一化覆盖 | 所有块都没碰到的照片 | 完全漏检块占该类漏检面积 | 输出范围外占该类漏检面积 | 范围内覆盖率 |',
'|---|---:|---:|---:|---:|---:|---:|']
for k,name in [('HE','大出血'),('SE','大软性渗出')]:
    a=s[k]['large'];c=v[k]
    lines.append(f"| {name} | {c['mean_photo_coverage']:.2%} | {a['normalized_coverage']:.2%} | {c['all_missed_photos']}/{c['photos']} | {a['missed_whole_px']/a['miss_px']:.2%} | {c['outside_field_percent_of_fn']:.2%} | {c['inside_coverage']:.2%} |")
lines+=['','漏检可以按整块是否触及来拆分，也可以按是否处于模型有效视野内来拆分。两种方式会重合，不可相加。全量统计保留范围外的标注像素。范围指 5.6 将对齐后的有效视野映射回原图所得区域，具体原因需要单独核查。','',
'## 复算','',
'在项目根目录使用 PowerShell。run.py 会验证冻结清单，调用 stage5/stable56/run_image.py 原始入口，仅额外记录有效视野。原图和标注按 [pairs60.csv](../../large_lesion_study/tjdr/pairs60.csv) 配对。runs 下按照片保留输出及哈希。原始任务分两个进程运行，分别使用 run.py 2 0 和 run.py 2 1，单进程顺序运行可使用以下命令。已有完整预测时校验后跳过。无需重建早期训练缓存。','',
'~~~powershell',"$python = './retina_centers/.venv_heatmap/Scripts/python.exe'",'& $python -X utf8 -B stage6/baseline61/run.py','& $python -X utf8 -B stage6/baseline61/evaluate.py --force','& $python -X utf8 -B stage6/baseline61/verify.py','& $python -X utf8 -B stage6/baseline61/report.py','& $python -X utf8 -B stage6/baseline61/notes.py','~~~','',
'verify.py 从 PNG 用另一种读取方式复算每张图的 Dice，并按原始标注外接矩形重新取出每一块，核验面积、命中及范围外像素。网页直接引用项目原图与预测掩膜，移动时需保留相对路径。','',
'冻结配置 SHA-256 为 `'+v['stable']+'`。']
(H/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
