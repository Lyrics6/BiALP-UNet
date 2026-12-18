"""Build an accessible Chinese experiment report and verify final artifacts."""
from pathlib import Path
import html
import json
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
sys.path.insert(0,str(ROOT))
from experiment import read,dump,digest,verify_frozen,branch_masks,truth,summarize,RULE_NAMES
from methods import data

NAMES=dict(pca='仅PCA',he='仅出血分支',paper4='仅论文4',baseline='原方案：PCA＋出血',
    union='直接合并三个分支',supported='论文4区域需靠近PCA',bright3='论文4补亮区（亮度差≥3）',
    bright6='论文4补亮区（亮度差≥6）',bright3_supported='论文4补亮区且靠近PCA',
    consensus='PCA与论文4区域互相确认',consensus_bright3='互相确认＋补亮区筛选')


def percent(v):
    return '—' if v is None else f'{v*100:.2f}%'


def picture(row,score,selected,label):
    masks,a,_=branch_masks(row)
    truths,_=truth(row,a['matrix'],a['fov'])
    gt=np.logical_or.reduce(list(truths.values()))
    rgb=data(row,('normalized',))['normalized']
    yy,xx=np.nonzero(a['fov'])
    y0,y1=max(0,int(yy.min())-12),min(rgb.shape[0],int(yy.max())+13)
    x0,x1=max(0,int(xx.min())-12),min(rgb.shape[1],int(xx.max())+13)
    try:
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
        small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
    except OSError:
        font=small=ImageFont.load_default()
    image=Image.new('RGB',(1200,1100),(16,22,30));draw=ImageDraw.Draw(image)
    draw.text((20,12),label+' · '+row['image_id'],font=font,fill='white')
    draw.text((20,48),'绿色：人工标注　红色：检测区域；四幅图裁至相同视野，仅便于观察，评分不变。',font=small,fill=(190,205,220))
    panels=[('标准化原图',None,None),('人工病灶位置',gt,(45,230,110)),
            (f"原方案 Dice {score['methods']['baseline']['dice']:.3f}",masks['baseline'],(255,50,65)),
            (f"开发选定方案 Dice {score['methods'][selected]['dice']:.3f}",masks[selected],(255,50,65))]
    for k,(title,mask,color) in enumerate(panels):
        x,y=10+(k%2)*600,100+(k//2)*480
        arr=rgb.copy()
        if mask is not None:
            arr[mask]=np.uint8(.35*arr[mask]+.65*np.array(color))
        panel=Image.fromarray(arr[y0:y1,x0:x1]);panel.thumbnail((580,432),Image.Resampling.LANCZOS)
        image.paste(panel,(x+(580-panel.width)//2,y+26));draw.text((x,y),title,font=small,fill='white')
    out=ROOT/'cases'/f"{row['image_id']}.jpg";out.parent.mkdir(exist_ok=True)
    image.save(out,quality=91)
    return out.relative_to(ROOT).as_posix()


def main():
    protocol=read(ROOT/'protocol.json');lock=read(ROOT/'selection_lock.json');selected=lock['selected']
    assert lock['experiment_code_sha256']==digest(ROOT/'experiment.py')
    assert lock['protocol_sha256']==digest(ROOT/'protocol.json')
    assert lock['dev_summary_sha256']==digest(ROOT/'results/development.json')
    results={name:read(ROOT/'results'/f'{name}.json') for name in ('development','confirmation','historical27')}
    frozen=verify_frozen()
    for result in results.values():
        recalculated=summarize(result['rows'])
        assert recalculated==result['summary']
        for row in result['rows']:
            for name in ('union','supported','bright3','bright6','bright3_supported'):
                assert row['methods'][name]['removed_tp']==0 and row['methods'][name]['removed_fp']==0
            for name in RULE_NAMES:
                m=row['methods'][name]
                assert m['tp']+m['fn']==row['gt_pixels']
    # Historical baseline must reproduce the earlier round bit-for-bit in counts.
    old={r['image_id']:r for r in read(PROJECT/'lesion_extension/lesion_benchmark_round1/source_he96.json')}
    for row in results['historical27']['rows']:
        for key in ('tp','fp','fn'):
            assert row['methods']['baseline'][key]==old[row['image_id']]['native_'+key]
    receipt=read(ROOT/'download_receipt.json')
    for entry in receipt['files']:
        assert digest(ROOT/'data'/entry['path'])==entry['sha256']
    for row in protocol['rows']:
        folder=ROOT/'prepared_v6'/row['image_id'];meta=read(folder/'metadata.json')
        assert meta['stages_sha256']==digest(folder/'stages.npz')
        assert meta['source_sha256']==row['sha256']
        assert meta['input_manifest_sha256']==digest(ROOT/'manifest.json')
        assert meta['basic_manifest_sha256']==protocol['basic_manifest_sha256']
        assert meta['outside_repair_max_abs_change']==0
    dev,confirm,historical=[results[n]['summary'] for n in ('development','confirmation','historical27')]
    comp=read(ROOT/'results/confirmation_comparison.json')
    delta=confirm[selected]['macro_dice']-confirm['baseline']['macro_dice']
    ci=comp['uncertainty']['ci95']
    interpretation=('新留出图上，开发选定的区域融合提高了平均重合度。' if delta>0 else
                    '新留出图上，开发选定的区域融合没有提高平均重合度。')
    certainty=('配对图像重采样的95%区间仍跨过0，现有样本不能确认这是稳定提升。' if ci[0]<=0<=ci[1] else
               '本次配对图像重采样的95%区间未跨过0；仍需更多来源与患者级验证。')
    text=(f'本轮完成：新增120张带四类病灶位置标注的DDR照片。80张开发、40张留出；官方测试集未使用。\n'
          f'冻结V6基础与全部模型权重，仅比较区域融合。开发选定：{NAMES[selected]}。\n'
          f"开发Dice：{dev['baseline']['macro_dice']:.4f} → {dev[selected]['macro_dice']:.4f}。\n"
          f"40张留出Dice：{confirm['baseline']['macro_dice']:.4f} → {confirm[selected]['macro_dice']:.4f}。\n"
          f"留出平均召回：{percent(confirm['baseline']['macro_recall'])} → {percent(confirm[selected]['macro_recall'])}。\n"
          f"留出每图误报像素：{confirm['baseline']['mean_fp_pixels']:.1f} → {confirm[selected]['mean_fp_pixels']:.1f}（1024×762画布）。\n"
          f"历史27图Dice：{historical['baseline']['macro_dice']:.4f} → {historical[selected]['macro_dice']:.4f}；仅作历史对照，未参与选择。\n"
          f'{interpretation}{certainty}\n'
          'Dice是预测区域与人工标注的重合程度，不是图像分类准确率。标注为病灶候选定位，不是疾病诊断。\n'
          '与4943张旧图做了文件与内容近似筛查；无达到既定排除条件的照片。不证明全部裁剪版本或患者关系已排除。\n'
          '本次仅调整融合规则，尚未用新图重新训练PCA或出血网络。全部正负结果保留。\n')
    (ROOT/'本轮结果.txt').write_text(text,encoding='utf8')
    lookup={r['image_id']:r for r in protocol['rows']}
    rows=results['confirmation']['rows']
    ordered=sorted(rows,key=lambda r:r['methods'][selected]['dice']-r['methods']['baseline']['dice'])
    choices=[('改善最多的留出图',ordered[-1]),('退步最多的留出图',ordered[0]),('变化居中的留出图',ordered[len(rows)//2])]
    pictures=[]
    for label,row in choices:
        pictures.append((label,picture(lookup[row['image_id']],row,selected,label)))
    def table(summary,names):
        body=''.join(f"<tr class={'chosen' if n==selected else ''}><td>{html.escape(NAMES[n])}</td>"
          f"<td>{summary[n]['macro_dice']:.4f}</td><td>{percent(summary[n]['macro_recall'])}</td>"
          f"<td>{percent(summary[n]['macro_precision'])}</td><td>{summary[n]['mean_fp_pixels']:.0f}</td></tr>" for n in names)
        return '<div class=scroll><table><tr><th>方法</th><th>平均Dice ↑</th><th>召回 ↑</th><th>精确率 ↑</th><th>每图误报像素 ↓</th></tr>'+body+'</table></div>'
    primary=list(dict.fromkeys(['baseline','union',selected]))
    source_links='<a href="https://github.com/nkicsl/DDR-dataset">DDR作者仓库与许可</a> · <a href="https://huggingface.co/datasets/ctmedtech/DDR-dataset">本次下载的公开镜像</a>'
    contribution=''.join(f"<tr><td>{c}</td><td>{percent(confirm['baseline']['class_recall'][c]['recall'])}</td><td>{percent(confirm[selected]['class_recall'][c]['recall'])}</td><td>{confirm[selected]['class_recall'][c]['n']}</td></tr>" for c in ('MA','HE','EX','SE'))
    final=confirm[selected]
    source_detail=(f"相对原方案，选定融合在40张留出图中新增正确病灶像素{final['added_tp']}、新增误报像素{final['added_fp']}；"
                   f"同时去掉原有正确病灶像素{final['removed_tp']}、去掉误报像素{final['removed_fp']}。")
    coverage=float(np.mean([r['irb_coverage'] for r in rows]))
    review=sum(bool(r['center_review_reasons']) for r in rows)
    images=''.join(f'<figure><figcaption>{html.escape(label)}</figcaption><a href="{path}"><img src="{path}"></a></figure>' for label,path in pictures)
    report=f'''<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>病灶区域融合 · DDR新图实验</title>
<style>body{{font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif;max-width:1100px;margin:35px auto;padding:0 22px;color:#e3eaf2;background:#111923}}h1{{font-size:30px}}h2{{margin-top:35px;color:#8bd6c5}}a{{color:#81c8ff}}.lead,.card{{background:#1c2938;padding:20px;border-radius:12px;margin:20px 0}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse}}td,th{{border-bottom:1px solid #354557;padding:10px;text-align:left}}.chosen{{background:#193b39}}.muted{{color:#b0bdce}}img{{width:100%;border-radius:8px}}figure{{margin:25px 0}}summary{{cursor:pointer;font-weight:bold}}code{{color:#b7d4f5}}</style>
<a href="../项目总览.html">返回项目总览</a> · <a href="../lesion_extension/index.html">第一轮结果</a>
<h1>加入新病灶标注图后，三个分支如何配合？</h1>
<div class=lead><strong>{interpretation}</strong><p>新增120张DDR照片：80张选规则，40张留出检查。基础V6、PCA、出血网络和论文4模型权重全部保持冻结。</p>
<p>开发选定：<strong>{NAMES[selected]}</strong>。40张留出图平均Dice从 <strong>{confirm['baseline']['macro_dice']:.4f}</strong> 变为 <strong>{confirm[selected]['macro_dice']:.4f}</strong>。</p><p>{certainty}</p></div>
<p>选定规则的做法：出血分支照常保留；PCA与论文4的区域互相核对；论文4新增的区域还需要有局部亮度证据。论文4覆盖范围以外继续保留PCA候选。</p>
<h2>1. 先看留出图的结果</h2><p>这40张图不参与选规则。Dice越高，说明检测区域与人工标注越吻合；召回越高，说明漏掉的病灶越少。每图误报像素越少越好，统计在统一1024×762画布内。</p>{table(confirm,primary)}
<p>{source_detail}</p><p class=muted>选定方案相对原方案的Dice变化为{delta:+.4f}；2000次配对图像重采样95%区间为[{ci[0]:+.4f}, {ci[1]:+.4f}]。这是图像级估计，未证明患者级独立。</p>
<h2>2. 每个分支贡献什么？</h2><p>PCA寻找偏离正常背景的区域；出血分支主要补暗色出血类病灶；论文4提供另一种背景残差，重点检查它能否补亮色病灶。以下为同一批40张留出图，所有原生阈值沿用上一轮。</p>{table(confirm,['pca','he','paper4','baseline',selected] if selected!='baseline' else ['pca','he','paper4','baseline'])}
<table><tr><th>类别</th><th>原方案召回</th><th>选定方案召回</th><th>含该类标注的图数</th></tr>{contribution}</table><p class=muted>MA：微动脉瘤；HE：出血；EX：硬性渗出；SE：软性渗出。分类型只统计确有该类病灶的图。</p>
<h2>3. 改善和失败都保留</h2><p>自动展示留出图中改善最多、退步最多和变化居中的例子。点击可放大；没有按观感挑掉失败图。</p>{images}
<details><summary>展开80张开发图上的全部比较</summary><p>只依据下面的平均Dice选择融合规则；原方案也参加选择。确认结果出来后没有重新挑规则。</p>{table(dev,RULE_NAMES)}<p>局部亮度差取标准化绿通道减去σ=6高斯背景的连通区域中位数；3像素邻域、亮度差3或6及所有候选在开发评分前写入协议。互相确认保留出血分支，以及论文4覆盖范围以外的PCA区域。</p></details>
<details><summary>展开40张留出图上的全部比较</summary>{table(confirm,RULE_NAMES)}<p>展示所有预设对照只用于分析，当前选定方案仍由80张开发图确定。</p></details>
<details><summary>展开历史27张图上的固定对照</summary><p>这些图有历史使用记录。只作固定规则的兼容性比较，未用于本轮规则选择。原方案27张图的TP/FP/FN均与上一轮逐张一致。</p>{table(historical,primary)}</details>
<h2>4. 这轮能说明什么，不能说明什么？</h2><p>本轮检验的是<strong>已有模型之间的区域融合</strong>，没有用新图重新训练网络。新增图来自DDR的训练与验证目录；DDR官方测试集未使用，后续仍可另作测试。</p>
<p>定位指标在1024×762标准画布上计算，微小病灶在缩放中可能消失；分类型图数指变换后仍有该类标注的图，不等于原分辨率的逐像素检出率。论文4在这批留出图上平均覆盖{coverage*100:.1f}%的标准化视野，其覆盖范围以外的病灶仍计入漏检。冻结中心定位对{review}/40张图给出原有复核提示，所有图均保留，没有依成绩剔除。</p>
<p>对4943张旧图做了文件哈希、裁去黑边的外观指纹与血管细节核对，本轮未发现达到既定排除条件的照片。不同裁剪、不同眼别或患者关系仍可能未被识别，不能称患者级完全独立。</p>
<p>数据用于非商业课程研究，遵循原作者CC BY-NC-SA 4.0许可；镜像说明中的作者与许可存在不一致，本报告以作者仓库为准，保留版本、文件校验和与原始说明。{source_links}。引用：Li T, Gao Y, Wang K, Guo S, Liu H, Kang H. Information Sciences 501 (2019), 511–522, doi:10.1016/j.ins.2019.06.011。</p>
<p class=muted>输出是病灶候选位置，不是疾病诊断或疾病概率。小样本定位实验不能替代更大范围验证。</p>
<h2>可复查文件</h2><p><a href="本轮结果.txt">简明结果</a> · <a href="protocol.json">数据与规则协议</a> · <a href="selection_lock.json">开发选择锁定</a> · <a href="verification.json">核验</a> · <a href="results/confirmation.csv">40张逐图结果CSV</a> · <a href="README.txt">复现说明</a> · <a href="content_audit.json">内容筛查记录</a></p>
<p class=muted>2026-12-13 · 本轮目录单独保存；V6基础文件与第一轮代码、权重、阈值未修改。</p></html>'''
    (ROOT/'index.html').write_text(report,encoding='utf8')
    README='''病灶区域融合实验（2026-12-13）
先打开 index.html 或 本轮结果.txt。

使用项目现有Python，不变更环境：
retina_centers\\.venv_heatmap\\Scripts\\python.exe

顺序（均在D:\\数字图像处理工作目录运行）：
1. lesion_region_fusion_20261213/acquire_ddr.py：公开DDR镜像，固定修订和文件校验，支持已有文件恢复。需要网络。
2. lesion_region_fusion_20261213/build_protocol.py：旧图内容筛查、尺寸校验、冻结80张开发与40张确认角色。实验完成后不要修改或重建协议。
3. lesion_extension/prepare_parallel.py --manifest lesion_region_fusion_20261213/manifest.json --output lesion_region_fusion_20261213/prepared_v6 --workers 4
4. lesion_region_fusion_20261213/experiment.py cache --workers 3
5. lesion_region_fusion_20261213/experiment.py select --workers 3
6. lesion_region_fusion_20261213/experiment.py confirm --workers 3
7. lesion_region_fusion_20261213/experiment.py historical --workers 3
8. lesion_region_fusion_20261213/build_report.py

第一、二步只在最初建数据时使用。已有实验复现从第三步起即可，缓存需通过哈希验证。
predictions/<image_id>/branches.npz：冻结三个分支的原生候选、FOV及原图到标准画布矩阵。
prepared_v6/<image_id>/stages.npz：由原图重新运行冻结V6的标准化图、填充图、血管和出血等。
results/*.json与*.csv：11个预设对照逐图统计。规则不读取人工标注，评分时才读取位置标注。
selection_lock.json：只用开发图选定融合。确认/历史分数不更改选择。
无新网络权重；源图PCA96、HE、论文4继续使用第一轮已有权重和原生阈值。
运行预测新原图：predict.py --image 原图路径 --output 输出目录（默认使用开发选定规则，可用--method baseline对照）。

DDR引用与使用：Li T et al., Diagnostic Assessment of Deep Learning Algorithms for Diabetic Retinopathy Screening, Information Sciences 501 (2019) 511-522. doi:10.1016/j.ins.2019.06.011。
原始许可CC BY-NC-SA 4.0；仅作非商业课程研究；若分享衍生材料请保留署名与许可。
公开镜像修订、下载校验和、原作者和镜像README均已保存在本目录。没有原作者提供的逐文件校验和，镜像核验不等于原作者认证。
'''
    (ROOT/'README.txt').write_text(README,encoding='utf8')
    verification=dict(completed=True,frozen=frozen,download_files_verified=len(receipt['files']),
        fresh_V6_prepared_verified=len(protocol['rows']),selection_locked_before_confirmation=True,
        all_result_summaries_recomputed=True,historical27_baseline_counts_identical=True,
        report_cases=[p for _,p in pictures],new_weights_trained=False,
        selected_rule=selected,confirmation_comparison=comp,
        limitations=['Public mirror, no original-author per-file checksum','No patient-level independence guarantee',
                     'Small single-added-source confirmation set','Historical27 not novel blind test'])
    if (ROOT/'verification_e2e.json').exists():
        verification['raw_image_runtime']=read(ROOT/'verification_e2e.json')
    dump(ROOT/'verification.json',verification)
    artifacts=['protocol.json','manifest.json','selection_lock.json','experiment.py','acquire_ddr.py','build_protocol.py','build_report.py',
               'predict.py','verify_runtime.py','download_receipt.json','content_audit.json','verification.json',
               'results/development.json','results/confirmation.json','results/historical27.json','index.html','README.txt','本轮结果.txt']
    if (ROOT/'verification_e2e.json').exists():
        artifacts.append('verification_e2e.json')
    dump(ROOT/'receipt.json',dict(files=[dict(path=p,sha256=digest(ROOT/p)) for p in artifacts],
                                baseline_receipt_sha256=digest(PROJECT/'lesion_extension/round1_receipt.json')))
    state=read(PROJECT/'project_state.json');state['updated_on']='2026-12-13'
    state['extension']['next_experiment']=dict(root=ROOT.name,status='completed_and_verified',development=80,confirmation=40,
       report=ROOT.name+'/index.html',selected=selected,weight_training=False,
       confirmation_macro_dice_baseline=confirm['baseline']['macro_dice'],confirmation_macro_dice_fusion=confirm[selected]['macro_dice'],
       historical27_macro_dice=historical[selected]['macro_dice'],runtime_entry=ROOT.name+'/predict.py')
    dump(PROJECT/'project_state.json',state)
    overview=PROJECT/'项目总览.html';overview_text=overview.read_text(encoding='utf8')
    marker='<!-- DDR_REGION_FUSION_20261213 -->'
    if marker not in overview_text:
        block=f'{marker}<section style="padding:20px;margin:20px 0;border:1px solid #557a84;border-radius:10px"><h2>新增：病灶区域融合实验</h2><p>120张带病灶标注的DDR新图，80开发＋40留出。留出Dice：{confirm["baseline"]["macro_dice"]:.4f} → {confirm[selected]["macro_dice"]:.4f}。</p><a href="lesion_region_fusion_20261213/index.html">打开新实验报告</a></section>'
        overview_text=overview_text.replace('<div class="flow"',block+'<div class="flow"',1) if '<div class="flow"' in overview_text else overview_text.replace('</main>',block+'</main>')
        overview_text=overview_text.replace('更新：2026-12-12。','更新：2026-12-13。',1)
        overview.write_text(overview_text,encoding='utf8')
    print(text,flush=True)
    print('REPORT_AND_VERIFICATION_COMPLETE',flush=True)


if __name__=='__main__':
    main()
