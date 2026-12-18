"""Frozen mixed-source comparison on all teacher files and two held-out sets."""
from pathlib import Path
import csv,hashlib,html,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from balanced_centers_experiment import load_base,read,WORK,OUT,sha,stats,infer
from prepare_external_palm import save
from retina_centers.balanced_anatomy import apply_prior
from retina_centers.heatmap_anatomy import regularize_heatmap
from retina_centers.heatmap_fusion import heatmap_point
from retina_centers.detector import read_image,write_image

NAMES=dict(submission='教师数据组合提交版',mixed408='此前IDRiD408+PALM混合模型',balanced='兼顾两域验证选型版')
ROLES=dict(teacher413='all_teacher_reference_including_training_pool_not_independent',
           palm_testing='held_out_PALM_previously_reviewed_not_used_for_this_selection',
           official_idrid_test='new_official_test_excluding_pixel_duplicates_not_used_for_selection')


def csv_write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));writer.writeheader();writer.writerows(rows)


def convert_teacher_submission():
    rows=[]
    for r in csv.DictReader((ROOT/'results/submission_centers_v1/predictions.csv').open(encoding='utf-8-sig')):
        value=dict(image_id=r['image_id'],method='submission',cohort='teacher413',evaluation_role=ROLES['teacher413'],
                   fov_diameter=float(r['estimated_fov_diameter']),image_path=r['image_path'],width=int(r['width']),height=int(r['height']))
        for h in ['od','fovea']:
            value[h+'_valid']=True
            for key in [h+'_x',h+'_y','gt_'+h+'_x','gt_'+h+'_y',h+'_error_px',h+'_error_fov']:value[key]=float(r[key])
        rows.append(value)
    assert len(rows)==413;return rows


def draw(r,item,path):
    image=read_image(item['image_path']);h,w=image.shape[:2];scale=1000/max(w,h)
    image=cv2.resize(image,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    image=cv2.copyMakeBorder(image,0,72,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
    for key,color in [('od',(0,220,255)),('fovea',(255,220,0))]:
        p=tuple(round(r[key+'_'+v]*scale) for v in ['x','y']);cv2.drawMarker(image,p,color,cv2.MARKER_TILTED_CROSS,18,2,cv2.LINE_AA)
        if r[key+'_valid']:
            gt=tuple(round(r['gt_'+key+'_'+v]*scale) for v in ['x','y']);cv2.drawMarker(image,gt,(0,255,0),cv2.MARKER_CROSS,18,2,cv2.LINE_AA);cv2.line(image,p,gt,color,1,cv2.LINE_AA)
    cv2.putText(image,r['image_id']+' / '+r['method'],(8,image.shape[0]-46),0,.52,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(image,'GT green +; OD yellow x; Fovea cyan x',(8,image.shape[0]-20),0,.5,(240,240,240),1,cv2.LINE_AA);write_image(path,image)


def decode(method,maps,pos,item,c83,c408,balanced):
    if method=='submission':
        source=maps['initial_full'][pos];od=heatmap_point((maps['control_a'][pos,1]+maps['control_b'][pos,1])/2,item['geometry'])
        anchor=heatmap_point(source[1],item['geometry'])
        fvheat=regularize_heatmap(source[0],item['geometry'],anchor,item['radius'],c408['prior'],c408['prior_strength'])
    else:
        source=maps['mixed_full'][pos] if method=='mixed408' else sum(maps[n][pos] for n in balanced['members'])/len(balanced['members'])
        od=heatmap_point(source[1],item['geometry'])
        fvheat=source[0] if method=='mixed408' else apply_prior(source[0],item['geometry'],od,item['radius'],balanced['postprocess'])
    fv=heatmap_point(fvheat,item['geometry']);return od,fv


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    chosen=read(OUT/'frozen_selection.json');assert chosen['protocol_sha256']==sha(WORK/'protocol.json')
    audit=read(WORK/'idrid_official_test_audit.json');assert audit['mirror_training_image_byte_matches']==audit['mirror_training_label_matches']==413
    # The lock is written before the first new official test forward pass.
    lock=dict(selection_sha256=sha(OUT/'frozen_selection.json'),idrid_test_audit_sha256=sha(WORK/'idrid_official_test_audit.json'),
              test_policy='Frozen model and common postprocess; no official test result drives any selection')
    if (OUT/'before_new_test_lock.json').exists():assert read(OUT/'before_new_test_lock.json')==lock
    else:save(OUT/'before_new_test_lock.json',lock)
    cache,split,c83,c408=load_base();teacher=[i for i,r in enumerate(cache) if r['source']=='IDRiD'];assert len(teacher)==413
    extra=torch.load(WORK/'idrid_official_test_cache.pt',weights_only=False);offset=len(cache);cache.extend(extra)
    idtest=[offset+i for i,r in enumerate(extra) if r['experiment_eligible']]
    cohorts=dict(teacher413=teacher,palm_testing=split['palm_testing'],official_idrid_test=idtest)
    all_rows=[];summaries={};by_id={r['image_id']:r for r in cache}
    members=sorted(set(['initial_full','mixed_full','control_a','control_b']+chosen['members']))
    for cohort,indices in cohorts.items():
        maps={n:np.load(infer(n,cache,indices,cohort),mmap_mode='r') for n in members};summaries[cohort]={}
        for method in NAMES:
            path=OUT/'benchmark'/cohort/(method+'_predictions.json')
            if method=='submission' and cohort=='teacher413':records=convert_teacher_submission()
            else:
                records=[]
                for pos,i in enumerate(indices):
                    item=cache[i];od,fv=decode(method,maps,pos,item,c83,c408,chosen)
                    row=dict(image_id=item['image_id'],method=method,cohort=cohort,evaluation_role=ROLES[cohort],
                             fov_diameter=2*item['radius'],image_path=str(Path(item['image_path']).relative_to(ROOT)),
                             width=item['geometry']['original_size'][0],height=item['geometry']['original_size'][1])
                    for key,k,point in [('od',1,od),('fovea',0,fv)]:
                        valid=bool(item['valid'][k]);gt=item['original_points'][k];e=float(np.linalg.norm(point-gt)) if valid else None
                        row.update({key+'_valid':valid,key+'_x':float(point[0]),key+'_y':float(point[1]),
                                    'gt_'+key+'_x':float(gt[0]) if valid else None,'gt_'+key+'_y':float(gt[1]) if valid else None,
                                    key+'_error_px':e,key+'_error_fov':e/(2*item['radius']) if valid else None})
                    records.append(row)
            save(path,records);csv_write(path.with_suffix('.csv'),records);summaries[cohort][method]=stats(records);all_rows.extend(records)
        print('Benchmark',cohort,json.dumps({m:{h:round(s[h]['mean_px'],3) for h in ['od','fovea']} for m,s in summaries[cohort].items()}),flush=True)
        del maps
    save(OUT/'benchmark_summary.json',summaries)
    flat=[]
    for cohort,methods in summaries.items():
        for method,values in methods.items():
            for key,value in values.items():flat.append(dict(cohort=cohort,method=method,name=NAMES[method],center=key,**value))
    csv_write(OUT/'三类图像_误差汇总.csv',flat)
    for i,r in enumerate([r for r in all_rows if r['method']=='balanced']):
        r['overlay_path']='overlays/'+r['image_id']+'.jpg';draw(r,by_id[r['image_id']],OUT/r['overlay_path'])
        if (i+1)%150==0:print('Balanced report overlays',i+1,flush=True)
    display=[r for r in all_rows if r['method']=='balanced'];save(OUT/'balanced_all_predictions.json',display)
    summary_rows=''.join(f"<tr><td>{r['cohort']}</td><td>{html.escape(r['name'])}</td><td>{r['center']}</td><td>{r['n']}</td><td>{r['mean_px']:.2f}</td><td>{r['p90_px']:.2f}</td><td>{r['max_px']:.2f}</td><td>{100*r['mean_fov']:.2f}%</td><td>{100*r['within_5pct_fov']:.2f}%</td></tr>" for r in flat)
    case_rows=''.join(f"<tr><td>{r['cohort']}</td><td>{r['image_id']}</td><td>{r['od_error_px'] if r['od_valid'] else '无标注'}</td><td>{r['fovea_error_px'] if r['fovea_valid'] else '无标注'}</td><td><a href='{r['overlay_path']}' target='_blank'>查看</a></td></tr>" for r in display)
    note=f'''教师413：固定模型全量输出与人工点对照，包含训练池图片，非独立测试；提交版黄斑训练池408张，原混合版IDRiD训练池408张，兼顾版IDRiD训练池83张，不能将全量误差差值视为公平的泛化比较。
PALM：去重384张测试文件，视盘有效标注368、黄斑382，未用于本轮选型，但此前实验看过其结果。
新增IDRiD官方测试：原103张中排除1张与老师IDRiD_118完全重复的TEST_064，保留102张。镜像内413训练图及其坐标与教师源文件全部一致。新增102张从未训练或用于本轮选择。
选型：{chosen['name']}，两中心、两类验证数据的最坏相对均值倍率{chosen['worst_ratio']:.4f}，是否满足预设探索目标：{chosen['meets_adequacy']}。选型只使用历史IDRiD325张和PALM验证396张，一个配置用于所有输入，不读取图像ID或人工点来切换方法。
训练和标注：PALM可用训练池399张，缺失中心标注逐头屏蔽，视盘标注为官方掩膜质心；IDRiD是人工点，两者定义不完全相同。FOV为图像估计，≤5%是项目自定指标。
这是对现有两种数据分布的实证评价，不能保证所有病种、相机或患者上的表现。患者ID不可用，只核验图像去重隔离。
所有泛化结果均为固定模型实际预测，未使用五折预测拼接。''' 
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>兼顾IDRiD与PALM：固定模型评估</title><style>body{{font:15px system-ui;max-width:1400px;margin:28px auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}td,th{{padding:7px;border-bottom:1px solid #ddd;text-align:left}}pre{{white-space:pre-wrap;background:#f3f6f8;padding:18px}}</style><h1>固定模型：教师全量、PALM与新增官方测试</h1><pre>{html.escape(note)}</pre><p><a href="三类图像_误差汇总.csv">汇总CSV</a> · <a href="benchmark_summary.json">统计JSON</a> · <a href="frozen_selection.json">冻结选型</a></p><table><tr><th>图像集</th><th>版本</th><th>中心</th><th>有效数</th><th>均值px</th><th>P90px</th><th>最大px</th><th>均值/FOV</th><th>≤5%FOV</th></tr>{summary_rows}</table><h2>兼顾版逐图查看</h2><input id="query" placeholder="图像名或图像集"><table id="cases"><tr><th>图像集</th><th>图像名</th><th>视盘误差px</th><th>黄斑误差px</th><th>叠加图</th></tr>{case_rows}</table><script>document.getElementById('query').oninput=function(){{for(const r of document.querySelectorAll('#cases tr:not(:first-child)'))r.hidden=!r.textContent.includes(this.value)}};</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf8');(OUT/'评估口径.txt').write_text(note,encoding='utf-8-sig')
    print('Balanced benchmark complete',OUT/'index.html',flush=True)


if __name__=='__main__':main()
