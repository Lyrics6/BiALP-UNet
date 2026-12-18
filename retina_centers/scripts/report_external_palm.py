"""Export all controls, regressions and external test scores without per-image selection."""
from pathlib import Path
import csv,html,json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np
from retina_centers.detector import read_image,write_image
from external_palm_experiment import OUT,WORK,RECIPES,sha
from prepare_external_palm import save

NAMES={'baseline83':'原83张双模型','control83':'83张继续训练对照','mixed83':'83张+PALM混合训练',
       'baseline408':'原408张全量模型','control408':'408张继续训练对照','mixed408':'408张+PALM混合训练'}


def read(path):return json.loads(path.read_text(encoding='utf8'))


def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def flatten(r):
    out={k:v for k,v in r.items() if not isinstance(v,list) and k not in ['od_gt','fovea_gt']}
    for key in ['od','fovea']:
        out[key+'_x'],out[key+'_y']=r[key+'_center'];gt=r[key+'_gt']
        out['gt_'+key+'_x']=gt[0] if gt else '';out['gt_'+key+'_y']=gt[1] if gt else ''
    out['raw_fovea_x'],out['raw_fovea_y']=r['raw_fovea_center']
    return out


def picture(r,path):
    image=read_image(Path(r['image_path']));h,w=image.shape[:2];scale=900/max(w,h)
    image=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    image=cv2.copyMakeBorder(image,0,74,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
    for key,color in [('od',(0,220,255)),('fovea',(255,220,0))]:
        point=tuple(round(v*scale) for v in r[key+'_center']);cv2.drawMarker(image,point,color,cv2.MARKER_TILTED_CROSS,18,2,cv2.LINE_AA)
        if r[key+'_valid']:
            gt=tuple(round(v*scale) for v in r[key+'_gt']);cv2.drawMarker(image,gt,(0,255,0),cv2.MARKER_CROSS,18,2,cv2.LINE_AA)
            cv2.line(image,gt,point,color,1,cv2.LINE_AA)
    y=image.shape[0]-50
    for text in [r['image_id']+' | '+r['recipe'], 'GT: green +; prediction: OD yellow x / fovea cyan x']:
        cv2.putText(image,text,(8,y),0,.48,(240,240,240),1,cv2.LINE_AA);y+=25
    write_image(path,image)


def main():
    cv2.setNumThreads(2);audit=read(WORK/'data_audit.json');selection=read(OUT/'frozen_selection.json')
    idmetrics=read(OUT/'idrid_summary.json');val=read(OUT/'palm_validation/summary.json');test=read(OUT/'palm_testing/summary.json')
    summaries=[];details=[]
    for cohort,recipes in [('id325',['baseline83','control83','mixed83']),('id330',['baseline83','control83','mixed83']),
                           ('palm_validation',list(RECIPES)),('palm_testing',list(RECIPES))]:
        for recipe in recipes:
            rows=read(OUT/cohort/(recipe+'_predictions.json'))
            csv_write(OUT/'csv'/f'{cohort}_{recipe}.csv',[flatten(r) for r in rows]);details.extend(rows)
            metrics=idmetrics[recipe][cohort] if cohort.startswith('id') else (val if cohort=='palm_validation' else test)[recipe]
            for key,score in metrics.items():
                summaries.append(dict(cohort=cohort,recipe=recipe,name=NAMES[recipe],center=key,
                                      prior_strength=.5 if cohort.startswith('id') else selection['prior_strength'][recipe],**score))
    csv_write(OUT/'全部实验_误差汇总.csv',summaries)
    training=[]
    for path in sorted((WORK/'models').glob('*/provenance.json')):
        metadata=read(path);sampled=metadata['sampled_ids']
        training.append(dict(model=path.parent.name,steps=metadata['settings']['steps'],draws=len(sampled),
                             idrid_draws=sum(n.startswith('IDRiD_') for n in sampled),palm_draws=sum(n.startswith('PALM_') for n in sampled),
                             idrid_unique_sampled=len({n for n in sampled if n.startswith('IDRiD_')}),
                             palm_unique_sampled=len({n for n in sampled if n.startswith('PALM_')})))
    csv_write(OUT/'训练抽样计数.csv',training)
    fusion=read(OUT/'fusion/summary.json');fusion_test=read(OUT/'fusion/palm_testing/summary.json')
    fusion_selection=read(OUT/'fusion/frozen_selection.json');fusion_table=[]
    for name,values in fusion.items():
        for cohort in ['id325','id330','palm_testing']:
            rows=read(OUT/'fusion'/cohort/(name+'_predictions.json'))
            csv_write(OUT/'csv'/f'{cohort}_{name}.csv',[flatten(r) for r in rows])
        fusion_table.append(dict(recipe=name,alpha=values['alpha'],id325_od_mean=values['id325']['od']['mean_px'],
                                 id325_fovea_mean=values['id325']['fovea']['mean_px'],id325_fovea_p90=values['id325']['fovea']['p90_px'],
                                 palm_test_fovea_mean=fusion_test[name]['fovea']['mean_px']))
    csv_write(OUT/'固定比例融合_误差.csv',fusion_table)
    # Paired regression table includes every unique IDRiD case, including all deteriorations.
    a={r['image_id']:r for r in read(OUT/'id325/baseline83_predictions.json')}
    b={r['image_id']:r for r in read(OUT/'id325/control83_predictions.json')}
    c={r['image_id']:r for r in read(OUT/'id325/mixed83_predictions.json')}
    paired=[]
    for name in a:
        row=dict(image_id=name)
        for key in ['od','fovea']:
            row.update({f'{key}_baseline_px':a[name][key+'_error_px'],f'{key}_control_px':b[name][key+'_error_px'],
                        f'{key}_mixed_px':c[name][key+'_error_px'],f'{key}_mixed_minus_baseline_px':c[name][key+'_error_px']-a[name][key+'_error_px'],
                        f'{key}_mixed_minus_control_px':c[name][key+'_error_px']-b[name][key+'_error_px']})
        paired.append(row)
    csv_write(OUT/'325张_逐图变化.csv',paired)
    pair_counts={key:dict(better=sum(r[f'{key}_mixed_minus_baseline_px']<0 for r in paired),worse=sum(r[f'{key}_mixed_minus_baseline_px']>0 for r in paired),
                          mean_change_px=float(np.mean([r[f'{key}_mixed_minus_baseline_px'] for r in paired]))) for key in ['od','fovea']}
    save(OUT/'paired_changes.json',pair_counts)
    # Explicitly record the conclusion before generating presentation assets.
    acceptance=dict(target_regression='id325',external_selection=selection['selected_on_validation'],
                    mixed83_beats_baseline_both_means=all(idmetrics['mixed83']['id325'][k]['mean_px']<idmetrics['baseline83']['id325'][k]['mean_px'] for k in ['od','fovea']),
                    mixed83_beats_control_both_means=all(idmetrics['mixed83']['id325'][k]['mean_px']<idmetrics['control83']['id325'][k]['mean_px'] for k in ['od','fovea']),
                    default_changed=False,reason='Keep production frozen; any optional external model and its results have separate entry points. IDRiD325 is historical regression, not a newly collected independent test.')
    save(OUT/'conclusion.json',acceptance)
    chosen=selection['selected_on_validation']['408'];external=read(OUT/'palm_testing'/(chosen+'_predictions.json'))
    for i,r in enumerate(list(c.values())+external):
        picture(r,OUT/'overlays'/f"{r['image_id']}_{r['recipe']}.jpg")
        if (i+1)%150==0:print('Report overlays',i+1,flush=True)
    desc=f'''当前最佳均值版已先行导出：results/best_centers_snapshot_v1。
本轮外部数据：PALM 官方1200张；去除完全相同的解码像素后，训练{audit['clean_counts']['Training']['images']}张、验证{audit['clean_counts']['Validation']['images']}张、测试{audit['clean_counts']['Testing']['images']}张。
原文件和官方划分不改动，实验筛选优先 Training > Validation > Testing；重复清单见 data_audit.json。
PALM 黄斑(0,0)代表不可见；对应头不训练、不计误差。视盘中心来自官方分割掩膜的前景质心，与 IDRiD 人工点标注定义有差别。
三份起始权重、两个轨道：原83张训练的A/B双模型、原408张全量单模型。每份权重分别做原数据继续训练与50%PALM混合训练；同起点、300更新、批量6、同学习率和EMA，详见 protocol.json。
这是固定计算预算的比较：对照每批6张IDRiD，混合每批3张IDRiD+3张PALM；两者IDRiD抽样次数不同。只研究这一种固定预算微调配方，不代表外部数据所有用法的上限。
325张：原330张中，剔除内部重复以及与原83训练集相同的图像。83轨道可用于此历史回归对照；408轨道看过这些图像，不能在此宣称测试成绩。
330张：保留老师原始清单，存在重复，只作为兼容对照。
PALM验证集选全局prior强度与模型；选择冻结后运行外部测试，测试结果不参与选型。全部对照和负向结果一并提供。
PALM 两种图像分辨率与 IDRiD 不同，跨数据集主要比较误差/FOV比例，不直接对比原始像素均值。
FOV由图像估计；误差为原图坐标欧氏距离；≤5%FOV表示error/(2*estimated_radius)≤0.05。各中心只统计有有效标注的样本，n见汇总。
≤5%FOV是项目自定的对比指标，课程PPT没有规定这条验收线。
可视化：绿色+是人工/掩膜质心参考；黄色×是预测视盘；青色×是预测黄斑；连线表示误差。
输出：全部实验_误差汇总.csv；csv目录各组逐图坐标、标注、像素/FOV误差；325张_逐图变化.csv 包含全部改善与退化；index.html 可筛选、排序查看。
模型文件位于 work/external_palm_v1/models，保留6次实际训练检查点、抽样ID、起点哈希与训练记录。原默认模型未替换。
来源：https://springernature.figshare.com/articles/dataset/Open_Fundus_Photograph_Dataset_with_Pathologic_Myopia_Recognition_and_Anatomical_Structure_Annotation/21299148
论文：https://arxiv.org/html/2305.07816
本次数据许可：CC0；官方归档MD5已核验。可复现命令见 docs/外部数据训练_PALM对照.md。
训练池数量不等于每张都在这次微调被抽中：每次固定1800个增强抽样；混合模型900次IDRiD+900次PALM，实际不同图片数见训练抽样计数.csv。例如mixed_full抽到350张不同PALM图，另有49张本次未抽中。
补充固定融合：视盘用control83热图；黄斑在baseline83与mixed83热图间预设alpha=0/0.25/0.5，再用同一先验。325张历史回归最低为alpha=0.25，黄斑37.156px，相比原基线37.199px只减少0.043px，P90未改善，不能称作实质提升；此前最佳扩样本折外方案在同325张为36.763px。所有融合结果保留，未替换默认。
外部候选已导出为retina_centers/models/external_palm_v1，可用run_external_palm_demo.bat或scripts/detect_external_palm.py运行；选型基于PALM验证集，适合作为泛化实验版，未证明提升IDRiD精度。
'''
    (OUT/'说明.txt').write_text(desc,encoding='utf-8-sig')
    for name in ['protocol.json','data_audit.json','download_verified.json']:
        (OUT/name).write_bytes((WORK/name).read_bytes())
    rows_html=''.join(f"<tr><td>{r['cohort']}</td><td>{html.escape(r['name'])}</td><td>{r['center']}</td><td>{r['n']}</td><td>{r['mean_px']:.3f}</td><td>{r['p90_px']:.3f}</td><td>{100*r['mean_fov']:.3f}%</td><td>{100*r['within_5pct_fov']:.2f}%</td></tr>" for r in summaries)
    table_data=[]
    for cohort,recipe,records in [('id325','mixed83',list(c.values())),('palm_testing',chosen,external)]:
        for r in records:table_data.append(dict(cohort=cohort,recipe=recipe,id=r['image_id'],od=r['od_error_px'],fovea=r['fovea_error_px'],image=f"overlays/{r['image_id']}_{recipe}.jpg"))
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>PALM外部训练对照</title><style>body{font:15px system-ui;max-width:1250px;margin:35px auto;color:#222}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:7px;border-bottom:1px solid #ddd;text-align:left}pre{white-space:pre-wrap;background:#f4f6f8;padding:18px}img{max-width:100%}select,input{padding:8px;margin:8px}</style><h1>外部数据训练：全部对照与误差</h1><pre>DESCRIPTION</pre><h2>误差汇总</h2><table><tr><th>数据</th><th>方法</th><th>中心</th><th>有效n</th><th>均值px</th><th>P90px</th><th>均值/FOV</th><th>≤5%FOV</th></tr>SUMMARY</table><h2>逐图查看</h2><p>绿色＋参考标注；黄色×视盘预测；青色×黄斑预测。缺失标注显示“无”。</p><select id="cohort"><option>id325</option><option>palm_testing</option></select><select id="sort"><option value="fovea">黄斑误差从大到小</option><option value="od">视盘误差从大到小</option></select><input id="filter" placeholder="按图片名筛选"><table><thead><tr><th>图像</th><th>方法</th><th>视盘误差px</th><th>黄斑误差px</th><th>标记图</th></tr></thead><tbody id="cases"></tbody></table><script>const cohort=document.getElementById('cohort'),sort=document.getElementById('sort'),filter=document.getElementById('filter'),cases=document.getElementById('cases');const data=DATA;function render(){let values=data.filter(r=>r.cohort===cohort.value&&r.id.includes(filter.value));values.sort((a,b)=>(b[sort.value]??-1)-(a[sort.value]??-1));cases.innerHTML=values.map(r=>`<tr><td>${r.id}</td><td>${r.recipe}</td><td>${r.od?.toFixed(2)??'无'}</td><td>${r.fovea?.toFixed(2)??'无'}</td><td><a href="${r.image}" target="_blank">查看</a></td></tr>`).join('')}cohort.onchange=sort.onchange=filter.oninput=render;render();</script></html>'''
    fusion_html='<h2>补充固定融合：历史回归探索</h2><table><tr><th>外部权重alpha</th><th>325张视盘均值px</th><th>325张黄斑均值px</th><th>黄斑P90px</th><th>PALM测试黄斑均值px</th></tr>'+''.join(f"<tr><td>{r['alpha']:g}</td><td>{r['id325_od_mean']:.3f}</td><td>{r['id325_fovea_mean']:.3f}</td><td>{r['id325_fovea_p90']:.3f}</td><td>{r['palm_test_fovea_mean']:.3f}</td></tr>" for r in fusion_table)+'</table>'
    page=page.replace('DESCRIPTION',html.escape(desc)).replace('SUMMARY',rows_html).replace('<h2>逐图查看</h2>',fusion_html+'<h2>逐图查看</h2>').replace('DATA',json.dumps(table_data,ensure_ascii=False))
    (OUT/'index.html').write_text(page,encoding='utf8')
    doc=['# PALM 外部数据训练对照','',desc,'','## IDRiD 去重325张：历史回归对照','',
         '| 方法 | 视盘均值px | 黄斑均值px | 黄斑P90px | 黄斑超过5%FOV |','|---|---:|---:|---:|---:|']
    for recipe in ['baseline83','control83','mixed83']:
        m=idmetrics[recipe]['id325'];doc.append(f"| {NAMES[recipe]} | {m['od']['mean_px']:.3f} | {m['fovea']['mean_px']:.3f} | {m['fovea']['p90_px']:.3f} | {m['fovea']['failed_5pct_fov']} |")
    doc+=['','## PALM 去重384张：外部留出集','',
          '有效视盘标注368张、黄斑382张。各方法强度在验证集选择，测试后不改；全列对照，无逐图选择。','',
          '| 方法 | prior强度 | 视盘均值/FOV | 黄斑均值/FOV | 黄斑≤5%FOV |','|---|---:|---:|---:|---:|']
    for recipe in RECIPES:
        m=test[recipe];doc.append(f"| {NAMES[recipe]} | {selection['prior_strength'][recipe]:g} | {100*m['od']['mean_fov']:.3f}% | {100*m['fovea']['mean_fov']:.3f}% | {100*m['fovea']['within_5pct_fov']:.2f}% |")
    doc+=['','## 复现','',r'在 `retina_centers` 运行：','',
          '```powershell',"$env:PYTHONUTF8='1'",
          "# 公共数据下载需要网络可用；脚本核验官方MD5",
          'python scripts/download_external_palm.py',
          '& .venv_heatmap/Scripts/python.exe scripts/prepare_external_palm.py',
          '& .venv_heatmap/Scripts/python.exe scripts/external_palm_experiment.py train',
          '& .venv_heatmap/Scripts/python.exe scripts/external_palm_experiment.py validate',
          '& .venv_heatmap/Scripts/python.exe scripts/external_palm_experiment.py test',
          '& .venv_heatmap/Scripts/python.exe scripts/fuse_external_palm.py select',
          '& .venv_heatmap/Scripts/python.exe scripts/fuse_external_palm.py test',
          '& .venv_heatmap/Scripts/python.exe scripts/export_external_model.py',
          '& .venv_heatmap/Scripts/python.exe scripts/report_external_palm.py',
          '& .venv_heatmap/Scripts/python.exe scripts/verify_external_palm.py',
          '& .venv_heatmap/Scripts/python.exe -m unittest discover -s tests -v','```','',
          'prepare会创建完整外部512输入缓存；保留下载原包，不提取与本任务无关的病灶掩膜。stepwise原缓存与原始权重为本轮起点，不能删除。',
          '协议、起点权重哈希、每次抽样ID与六次检查点均保存。verify检查所有逐图误差、划分隔离，并对9份基线/新权重重新前向核对。',
          '原默认推理入口保留。完整报告：results/external_palm_v1/index.html。']
    (ROOT/'docs/外部数据训练_PALM对照.md').write_text('\n'.join(doc)+'\n',encoding='utf8')
    path=ROOT/'deliverables/双中心_PALM外部训练对照_数据包_v1.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and p.suffix in ['.csv','.txt','.json']:z.write(p,p.relative_to(OUT))
    print('Report complete',path,flush=True)


if __name__=='__main__':main()
