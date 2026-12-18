"""Paired OOF contribution report for all predeclared stepwise variants."""
from pathlib import Path
import argparse,csv,hashlib,html,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from retina_centers.detector import DetectionResult,read_image,write_image
from retina_centers.reporting import write_csv,error_statistics,overlay

WORK=ROOT/'work/stepwise_v1';OUT=ROOT/'results/stepwise_v1'
LABELS={'small83':'① 每折83张 RGB对照','expanded':'② 扩大到每折326/327张',
        'vessel':'③ 扩大样本＋血管分支','local':'④ 再加高分辨率局部定位','local_half':'④补充：局部点混合50%'}


def collect(stage,truth):
    source='local' if stage=='local_half' else stage;records=[]
    for fold in range(5):
        path=WORK/source/f'fold_{fold}/oof.json'
        if not path.exists():return None
        part=json.loads(path.read_text(encoding='utf8'))
        for r in part:
            r=dict(r)
            if stage=='local_half':
                r['fovea_center']=r['half_blend_point'];t=truth[r['image_id']]
                r['fovea_error_px']=float(np.linalg.norm(np.array(r['fovea_center'])-[float(t['fovea_x']),float(t['fovea_y'])]))
            records.append(r)
    assert len(records)==408 and len({r['image_id'] for r in records})==408
    return {r['image_id']:r for r in records}


def export_row(r,t,stage,size):
    w,h=size
    row=dict(image_id=r['image_id'],fold=r['fold'],status='ok',method_version='stepwise_v1',stage=stage,width=w,height=h,
             od_x=r['od_center'][0],od_y=r['od_center'][1],fovea_x=r['fovea_center'][0],fovea_y=r['fovea_center'][1],
             estimated_fov_diameter=2*r['radius'],estimated_od_radius=.14*r['radius'],overlay_path=f'overlays/{r["image_id"]}.jpg')
    for key in ['od','fovea']:
        point=np.array(r[key+'_center']);gt=np.array([float(t[key+'_x']),float(t[key+'_y'])]);error=float(np.linalg.norm(point-gt))
        np.testing.assert_allclose(error,r[key+'_error_px'],atol=1e-8)
        assert np.isfinite(point).all() and 0<=point[0]<w and 0<=point[1]<h
        row.update({key+'_error_px':error,key+'_error_fov':error/(2*r['radius']),key+'_error_diagonal':error/np.hypot(w,h),
                    'gt_'+key+'_x':gt[0],'gt_'+key+'_y':gt[1]})
    return row


def main(partial=False):
    plan=json.loads((WORK/'plan.json').read_text(encoding='utf8'))
    truth={r['image_id']:r for r in csv.DictReader((ROOT/'data/idrid/annotations.csv').open(encoding='utf-8-sig'))}
    records={stage:collect(stage,truth) for stage in LABELS};complete={k:v for k,v in records.items() if v is not None}
    if len(complete)<5:
        print('Completed methods:',list(complete),flush=True)
        for key,rs in complete.items():print(key,'mean',np.mean([r['fovea_error_px'] for r in rs.values()]),flush=True)
        if not partial:raise RuntimeError('All planned folds must finish before final reporting')
        return
    OUT.mkdir(parents=True,exist_ok=True);rows={};stats={}
    for stage,rs in records.items():
        assert set(rs)==set(plan['canonical_ids'])
        rows[stage]=[export_row(rs[n],truth[n],stage,plan['image_sizes'][n]) for n in plan['canonical_ids']]
        folder=OUT/stage;folder.mkdir(exist_ok=True)
        write_csv(folder/'predictions.csv',rows[stage]);(folder/'predictions.jsonl').write_text(''.join(json.dumps(rs[n],ensure_ascii=False)+'\n' for n in plan['canonical_ids']),encoding='utf8')
        stats[stage]=dict(od=error_statistics(rows[stage],'od'),fovea=error_statistics(rows[stage],'fovea'))
        (folder/'summary.json').write_text(json.dumps(stats[stage],ensure_ascii=False,indent=2),encoding='utf8')
    for n in plan['canonical_ids']:
        for stage in ['expanded','vessel','local','local_half']:
            assert records[stage][n]['fold']==records['small83'][n]['fold']
        np.testing.assert_array_equal(records['vessel'][n]['od_center'],records['local'][n]['od_center'])
        np.testing.assert_array_equal(records['vessel'][n]['od_center'],records['local_half'][n]['od_center'])
    # Audit all20 model splits and fold-specific calibration provenance.
    checkpoints={}
    for stage in ['small83','expanded','vessel','local']:
        for fold in range(5):
            folder=WORK/stage/f'fold_{fold}';split=json.loads((folder/'split.json').read_text(encoding='utf8'))
            tr=set(split['training_ids']);va=set(split['held_out_ids']);p=plan['partitions'][fold]
            expected={plan['canonical_ids'][i] for i in p['small_training' if stage=='small83' else 'training']}
            assert tr==expected and va=={plan['canonical_ids'][i] for i in p['held_out']} and not tr&va
            if stage!='local':assert json.loads((folder/'prior.json').read_text(encoding='utf8'))['training_count']==len(tr)
            checkpoints[str(folder.relative_to(ROOT)/'model.pt')]=hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()
    differences=[];contributions=[]
    for before,after in [('small83','expanded'),('expanded','vessel'),('vessel','local'),('vessel','local_half')]:
        deltas=[]
        for n in plan['canonical_ids']:
            a=records[before][n]['fovea_error_px'];b=records[after][n]['fovea_error_px'];deltas.append(a-b)
            differences.append(dict(image_id=n,fold=records[after][n]['fold'],before=before,after=after,before_error_px=a,after_error_px=b,improvement_px=a-b))
        contributions.append(dict(before=before,after=after,mean_reduction_px=float(np.mean(deltas)),improved_over10=int(np.sum(np.array(deltas)>10)),
                                  worsened_over10=int(np.sum(np.array(deltas)<-10)),p90_before=stats[before]['fovea']['p90_px'],p90_after=stats[after]['fovea']['p90_px']))
    write_csv(OUT/'paired_changes.csv',differences)
    selected=min(stats,key=lambda k:(stats[k]['fovea']['mean_px'],stats[k]['fovea']['p90_px']))
    selection=dict(selected_recipe=selected,rule='lowest full408 OOF fovea mean; ties lower p90',metrics=stats[selected],
                   caution='Exploratory selection on reviewed cohort OOF, not unbiased external testing')
    (OUT/'selection.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2),encoding='utf8')
    # Secondary same-image comparison with the existing deployed two-model method.
    # Every reference image is outside that model's83 training images and outside
    # the corresponding new outer-fold model's training images.
    reference_ids=json.loads((ROOT/'results/verification_neural_centers_v1.json').read_text(encoding='utf8'))['filtered_evaluation']['unique_without_training_duplicate']['image_ids']
    assert len(reference_ids)==325 and set(reference_ids)<=set(plan['canonical_ids'])
    previous={r['image_id']:r for r in csv.DictReader((ROOT/'results/validation_neural_centers_v1/predictions.csv').open(encoding='utf-8-sig'))}
    reference={'previous_dual_model':{k:error_statistics([previous[n] for n in reference_ids],k) for k in ['od','fovea']}}
    for stage in LABELS:
        reference[stage]={k:error_statistics([r for r in rows[stage] if r['image_id'] in reference_ids],k) for k in ['od','fovea']}
    roi_covered=[]
    for n in plan['canonical_ids']:
        r=records['vessel'][n];target=np.array([float(truth[n]['fovea_x']),float(truth[n]['fovea_y'])])
        roi_covered.append(bool(np.all(np.abs(target-r['fovea_center'])<.4*r['radius'])))
    for i,n in enumerate(plan['canonical_ids']):
        image=read_image(ROOT/'data/idrid'/truth[n]['image_path'])
        for stage in LABELS:
            r=records[stage][n];result=DetectionResult(tuple(r['od_center']),tuple(r['fovea_center']),.14*r['radius'],2*r['radius'],0.,0.,[],image.shape[1::-1])
            write_image(OUT/stage/f'overlays/{n}.jpg',overlay(image,result,truth[n]))
        if (i+1)%80==0:print('Report overlays',i+1,'/408',flush=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7));colors=['#a68438','#4987af','#168d78','#a460a2','#d07845']
    english=['83 images','326/327 images','+ vessel branch','+ learned local','+ local blend0.5']
    for (stage,rs),color,label in zip(records.items(),colors,english):
        errors=np.sort([r['fovea_error_px'] for r in rs.values()]);axes[0].plot(errors,np.arange(1,409)/408*100,label=label,color=color)
        means=[np.mean([r['fovea_error_px'] for r in rs.values() if r['fold']==f]) for f in range(5)]
        axes[1].plot(range(5),means,marker='o',color=color,label=label)
    axes[0].set(xlim=(0,220),ylim=(0,100),xlabel='Fovea error (original px)',ylabel='Images within threshold (%)');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    axes[1].set(xticks=range(5),xlabel='Held-out fold',ylabel='Mean fovea error (px)');axes[1].grid(alpha=.2)
    fig.suptitle('N=408 unique images, identical held-out folds; fixed300 optimizer updates per global model')
    fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    tables=[]
    for stage,s in stats.items():
        v=s['fovea'];fails=sum(r['fovea_error_fov']>.05 for r in rows[stage])
        tables.append(f'<tr><td>{LABELS[stage]}</td><td>{v["mean_px"]:.2f}</td><td>{v["median_px"]:.2f}</td><td>{v["p90_px"]:.2f}</td><td>{v["max_px"]:.2f}</td><td>{v["success_at_0.02_fov"]:.1%}</td><td>{v["success_at_0.05_fov"]:.1%}</td><td>{fails}</td><td>{s["od"]["mean_px"]:.2f}</td></tr>')
    contribution_rows=''.join(f'<tr><td>{LABELS[r["before"]]} → {LABELS[r["after"]]}</td><td>{r["mean_reduction_px"]:+.2f}</td><td>{r["improved_over10"]}</td><td>{r["worsened_over10"]}</td></tr>' for r in contributions)
    def cases(names):
        cards=[]
        for n in names:
            title=html.escape(n);parts=[]
            for stage in LABELS:
                r=records[stage][n];link=f'{stage}/overlays/{n}.jpg'
                parts.append(f'<figure><a href="{link}"><img loading="lazy" src="{link}"></a><figcaption>{LABELS[stage]}：{r["fovea_error_px"]:.1f}px</figcaption></figure>')
            cards.append(f'<article><h3>{title}</h3><div class="grid">'+''.join(parts)+'</div></article>')
        return ''.join(cards)
    most_improved=sorted(plan['canonical_ids'],key=lambda n:records['small83'][n]['fovea_error_px']-records[selected][n]['fovea_error_px'],reverse=True)[:4]
    most_worsened=sorted(plan['canonical_ids'],key=lambda n:records['small83'][n]['fovea_error_px']-records[selected][n]['fovea_error_px'])[:4]
    all_links=''.join(f'<li><a href="{stage}/predictions.csv">{LABELS[stage]}：全部坐标</a> · <a href="{stage}/summary.json">统计</a></li>' for stage in LABELS)
    summary=dict(samples=408,stats=stats,contributions=contributions,selection=selection,protocol=plan,checkpoint_sha256=checkpoints,
                 previous_method_reference325=reference,
                 ground_truth_inside_predicted_local_roi_count=sum(roi_covered),
                 verification=dict(exact_duplicate_groups=len(plan['duplicates']),oof_coverage_all_methods=True,all20_model_splits_disjoint=True,
                                   local_od_unchanged=True,manual_labels_errors_and_bounds_match=True),
                 note='Historical330 results and previous dual-model ensemble use a different protocol and must not be subtracted as this ablation baseline')
    (OUT/'comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    reference_rows=''.join(f'<tr><td>{LABELS.get(stage,"此前默认双模型")}</td><td>{s["fovea"]["mean_px"]:.2f}</td><td>{s["fovea"]["p90_px"]:.2f}</td><td>{s["fovea"]["max_px"]:.2f}</td><td>{s["fovea"]["success_at_0.05_fov"]:.1%}</td><td>{s["od"]["mean_px"]:.2f}</td></tr>' for stage,s in reference.items())
    control_path=OUT/'vessel_input_controls.json'
    control=json.loads(control_path.read_text(encoding='utf8')) if control_path.exists() else None
    control_note=''
    if control:
        control_rows=''.join(f'<tr><td>{kind}</td><td>{v["mean_px"]:.2f}</td><td>{v["p90_px"]:.2f}</td><td>{v["success_at_0.05_fov"]:.1%}</td></tr>' for kind,v in control['conditions'].items())
        control_note='<h2>血管输入的补充诊断</h2><p>固定已训练的血管网络及同一批留出图，分别输入正确对齐的血管图(aligned)、全零血管图(zero)、另一张留出图的血管图(shuffled)。这只测已训练模型对输入的依赖，零图/错配图属于分布变化，不能替代同参数量随机分支的重训练对照。</p><table><tr><th>血管输入</th><th>黄斑均值px</th><th>P90px</th><th>≤5% FOV</th></tr>'+control_rows+'</table><p><a href="vessel_input_controls.csv">逐图血管输入诊断</a></p>'
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>黄斑分步贡献对照</title><style>body{{max-width:1350px;margin:32px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}}table{{border-collapse:collapse;width:100%}}th,td{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}img{{max-width:100%}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}figure{{margin:0}}article{{margin:32px 0}}a{{color:#126c91}}</style>
<h1>扩大样本 → 血管结构 → 高分辨率局部定位</h1><p>本轮先充分利用现有教师数据，没有混入外部数据。413个文件有5组完全相同图像，去重后408张；重复图片保留编号最小者及其原始人工点，其他人工点保留在协议记录中，不做平均或修改。固定五折，每折留出81/82张；每张图的预测只来自没有训练过它的对应模型。原始标注文件没有改写。</p>
<p>①每折从训练部分按固定随机种子抽83张重训RGB对照；②扩大到326/327张；③仅增加显式血管分支；④在③的基础上增加高分辨率局部网络。所有全局模型均是同一ResNet18 U-Net单模型＋水平翻转，初始RGB权重、随机种子、300次优化更新、批量6、增强规则和学习率一致，均从ImageNet初始化，不能从已见过部分待测图的旧83张定位权重开始。</p>
<p>固定1800个有放回采样的增强样本使全局优化步数一致，小数据自然会被重复更多次；②与③使用相同样本及增强顺序，血管支路以零输出开始。局部阶段另外增加一个网络和300次更新，它的贡献包含额外模型、训练与局部高分辨率信息，不能单独解释成分辨率的因果效果。</p>
<h2>共同408张折外结果</h2><table><tr><th>方法</th><th>黄斑均值px</th><th>中位px</th><th>P90px</th><th>最大px</th><th>≤2% FOV</th><th>≤5% FOV</th><th>&gt;5%张数</th><th>视盘均值px</th></tr>{''.join(tables)}</table>
<p>按全部折外黄斑均值选中：<strong>{LABELS[selected]}</strong>。这些数据已被多轮查看，且参与本轮方案选择；这是内部交叉验证结果，不是未见独立测试。当前历史默认37.04px来自另一批330张、另一划分和双模型融合，不能与本表直接相减来宣称改进幅度。</p>
<h2>每一步的配对变化</h2><p>正数表示平均误差减少，负数表示增加；同时展示改善和退化超过10px的张数。</p><table><tr><th>步骤</th><th>均值减少px</th><th>改善&gt;10px</th><th>退化&gt;10px</th></tr>{contribution_rows}</table><img src="comparison.png" alt="共同折外误差分布及每折结果">
<h2>与此前默认方法的共同325张回归对照</h2><p>另取旧默认模型没有训练过、去除重复后的325张图，比较它的既有输出与本轮相同图片的折外输出。本表用于观察新方案是否也优于现有工具；旧方法是双模型融合，本轮是单模型＋翻转，训练协议不同，所以本表不能用于拆分每个步骤的贡献，也不是独立外部测试。</p><table><tr><th>方法</th><th>黄斑均值px</th><th>P90px</th><th>最大px</th><th>≤5% FOV</th><th>视盘均值px</th></tr>{reference_rows}</table>{control_note}
<p><a href="paired_changes.csv">逐图每一步变化</a> · <a href="comparison.json">完整协议、模型哈希与核对</a> · <a href="selection.json">候选选择记录</a> · <a href="verification.json">模型权重和实际留出推理核对</a></p><ul>{all_links}</ul>
<h2>方法细节与边界</h2><p>血管分支输入两张图像生成的辅助图：多尺度暗线强度和局部血管密度；与RGB做相同几何增强，不读取人工血管标签。这些是结构提示，不是第三部分的正式血管分割结果。每折视盘—黄斑先验只拟合该方法的训练图及该折模型预测，强度固定0.5。</p>
<p>局部网络从同折③模型初始化RGB部分，仅预测黄斑。在训练图的粗预测点附近随机扰动裁剪中心，在原图上采样384×384图块，半宽约0.35–0.45倍FOV半径；测试固定0.4倍，只围绕预测点裁剪，绝不使用人工点居中。主分支完整采用局部预测，另预先报告与粗点各占50%的补充结果。视盘沿用③，因此局部阶段视盘误差逐图相同。预测后的检查发现，{sum(roi_covered)}/408张的人工黄斑在裁剪范围内；这只用于诊断，不参与裁剪。</p>
<p>固定相同优化步数是为了拆分训练量和新增模块的影响，不代表每种方法都已调到其最佳性能。特别是局部网络的训练扰动较宽，并且仅接收局部RGB，困难图片上可能缺少整图上下文；当前负结果只能用于评价本实现与预算，不能推断所有血管或局部定位方法都无效。</p>
<p>没有患者ID，无法证明患者级独立；本轮仅排除了字节相同图片交叉进入训练和留出部分。新的训练划分不再沿用旧83/330边界；原330张中的一部分现在会用于某折训练，旧330张不能继续充当新的独立测试集。外部103张官方IDRiD测试图及其他数据尚未纳入本轮评价。</p>
<h2>此前重点困难图片</h2>{cases(['IDRiD_015','IDRiD_089','IDRiD_148','IDRiD_207'])}<h2>相对小样本对照改善最大的4张</h2>{cases(most_improved)}<h2>退化最大的4张</h2>{cases(most_worsened)}
<p>绿色＋人工点，黄色×预测视盘，青色×预测黄斑。所有误差是原图像素，FOV阈值为项目自定。全部导出坐标均经过范围、人工点及误差核对。模型推理只接收图像。</p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf8')
    print(json.dumps(dict(stats=stats,contributions=contributions,selection=selection),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');args=parser.parse_args();main(args.partial)
