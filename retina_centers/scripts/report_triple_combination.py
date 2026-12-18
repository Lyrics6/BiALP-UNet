"""Verify the frozen 1+2+3 experiment and publish paired reports."""
import csv
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from retina_centers.detector import read_image
from retina_centers.triple import TripleCenterDetector,TRIPLE_MODEL_PATH
from retina_centers.position_prior import load_position_model,MODEL_PATH
from compare_results import compare


def read(path):
    rows=list(csv.DictReader(Path(path).open(encoding='utf-8-sig')))
    assert len(rows)==len({r['image_id'] for r in rows})
    return {r['image_id']:r for r in rows}


def main():
    cv2.setNumThreads(2)
    model=load_position_model(TRIPLE_MODEL_PATH)
    truth=read('data/idrid/annotations.csv');new={};old={};changed=[];fallback=0
    assert set(model['training_ids'])=={k for k,r in truth.items() if r['split']=='development'}
    assert model['base_model_sha256']==hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    for split in ['development','validation']:
        before=read(f'results/{split}_v5/predictions.csv')
        after=read(f'results/{split}_123/predictions.csv')
        assert before.keys()==after.keys()
        assert set(after)=={k for k,r in truth.items() if r['split']==split}
        for name,r in after.items():
            np.testing.assert_array_equal([float(r['od_x']),float(r['od_y'])],[float(before[name]['od_x']),float(before[name]['od_y'])])
            for key in ['od','fovea']:
                p=np.array([float(r[key+'_x']),float(r[key+'_y'])]);g=np.array([float(truth[name][key+'_x']),float(truth[name][key+'_y'])])
                np.testing.assert_array_equal(g,[float(r['gt_'+key+'_x']),float(r['gt_'+key+'_y'])])
                error=float(np.linalg.norm(p-g));np.testing.assert_allclose(error,float(r[key+'_error_px']),atol=1e-8)
                np.testing.assert_allclose(error/float(r['estimated_fov_diameter']),float(r[key+'_error_fov']),atol=1e-12)
                assert 0<=p[0]<float(r['width']) and 0<=p[1]<float(r['height'])
            if r['arcade_applied'].lower()!='true':
                np.testing.assert_allclose([float(r['fovea_x']),float(r['fovea_y'])],[float(before[name]['fovea_x']),float(before[name]['fovea_y'])],atol=1e-8,rtol=0)
                fallback+=1
            if split=='validation':
                changed.append(dict(image_id=name,improvement=float(before[name]['fovea_error_px'])-float(r['fovea_error_px'])))
        old.update(before);new.update(after)
    cases=[r['image_id'] for r in sorted(changed,key=lambda r:r['improvement'])[:3]+sorted(changed,key=lambda r:-r['improvement'])[:3]]
    names=set(cases)
    names.update(np.random.default_rng(123).choice(sorted(new),10,replace=False).tolist())
    detector=TripleCenterDetector();audit=[]
    for i,name in enumerate(sorted(names)):
        result,debug=detector.detect(read_image(Path('data/idrid')/truth[name]['image_path']),return_debug=True)
        r=new[name]
        np.testing.assert_allclose(result.od_center,[float(r['od_x']),float(r['od_y'])],atol=1e-8,rtol=0)
        np.testing.assert_allclose(result.fovea_center,[float(r['fovea_x']),float(r['fovea_y'])],atol=1e-8,rtol=0)
        assert debug['arcade_fit']['applied']==(r['arcade_applied'].lower()=='true')
        audit.append(dict(image_id=name,arcade_applied=debug['arcade_fit']['applied'],matches_export=True))
        print('Triple full-pipeline audit',i+1,'/',len(names),name,flush=True)
    output=Path('results/combination_123');output.mkdir(exist_ok=True)
    verification=dict(unique_images=413,labels_and_recomputed_errors_match=True,optic_disc_unchanged=True,
                      fallback_points_match_23=fallback,train_validation_overlap=0,full_pipeline_audit=audit,
                      original_23_model_unchanged=True,original_detector_sha256=hashlib.sha256(Path('retina_centers/detector.py').read_bytes()).hexdigest(),
                      triple_model_sha256=hashlib.sha256(TRIPLE_MODEL_PATH.read_bytes()).hexdigest())
    (output/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf8')
    summary=compare(Path('results/validation_v5'),Path('results/validation_123'),Path('results/comparison_123'),case_ids=cases)
    development=json.loads((output/'development_oof.json').read_text(encoding='utf8'))
    metrics=[];fig,axes=plt.subplots(1,2,figsize=(10.5,4.4))
    for folder,label,color in [('validation_v4','1: arcade','#b9851a'),('validation_v5','2+3','#168caa'),('validation_123','1+2+3','#af5892')]:
        s=json.loads((Path('results')/folder/'summary.json').read_text(encoding='utf8'))['fovea']
        cn={'validation_v4':'仅优先1','validation_v5':'优先2＋3（默认）','validation_123':'优先1＋2＋3'}[folder]
        metrics.append(f'<tr><td>{cn}</td><td>{s["mean_px"]:.2f}</td><td>{s["median_px"]:.2f}</td><td>{s["p90_px"]:.2f}</td><td>{s["max_px"]:.2f}</td><td>{s["success_at_0.02_fov"]:.1%}</td><td>{s["success_at_0.05_fov"]:.1%}</td></tr>')
        errors=np.sort([float(r['fovea_error_px']) for r in read(f'results/{folder}/predictions.csv').values()])
        axes[0].plot(errors,np.arange(1,len(errors)+1)/len(errors)*100,label=label,color=color)
    axes[0].set(xlim=(0,220),ylim=(0,100),xlabel='Fovea error (original px)',ylabel='Images within threshold (%)');axes[0].legend();axes[0].grid(alpha=.2)
    deltas=np.array([r['improvement'] for r in changed]);axes[1].hist(deltas,bins=30,color='#168caa')
    axes[1].axvline(0,color='#777',lw=1);axes[1].set(xlabel='2+3 error minus 1+2+3 error (px)',ylabel='Image count');axes[1].grid(alpha=.2)
    fig.suptitle('N=330, same-image regression; positive difference = triple improved')
    fig.tight_layout();fig.savefig(output/'comparison.png',dpi=160);plt.close(fig)
    cv_labels={'combined_23':'2＋3','arcade_refine_13':'1＋3','triple_direct':'1＋2＋3直接串联','triple_refit':'1＋2＋3重新拟合校正'}
    cvrows=''.join(f'<tr><td>{cv_labels[k]}</td><td>{v["mean_px"]:.2f}</td><td>{v["median_px"]:.2f}</td></tr>' for k,v in development['scores'].items())
    count=summary['fovea_changed']
    unchanged=sum(abs(r['improvement'])<1e-8 for r in changed)
    # The 2+3 default was retained from development scores before validation.
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>优先1＋2＋3组合实验</title>
<style>body{{max-width:1100px;margin:36px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}}table{{border-collapse:collapse;width:100%;margin:24px 0}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #ddd}}img{{max-width:100%}}a{{color:#126c91}}</style>
<h1>优先1＋2＋3：补充组合实验</h1>
<p>原默认方案2＋3以 v3 粗定位为起点。此次补测：先用上下血管弓修正粗定位方向（优先1），再做相对位置校正（优先2），最后进行原图局部精定位（优先3）。三个阶段沿用原参数，方向混合强度仍为0.35。</p>
<h2>先在83张开发图选择组合方式</h2>
<table><tr><th>方案</th><th>五折折外均值 px</th><th>中位 px</th></tr>{cvrows}</table>
<p>直接串联复用原2＋3位置校正；重新拟合方案仅用开发折训练与血管弓输出配套的校正系数。两者比较后选直接串联，再冻结到330张回归图。两种三项组合的开发均值都略差于2＋3，因此保留2＋3为默认。折外分数用于选型，不是外部测试估计。</p>
<h2>相同330张图的回归对比</h2>
<table><tr><th>方案</th><th>均值 px</th><th>中位 px</th><th>P90 px</th><th>最大 px</th><th>≤2% FOV</th><th>≤5% FOV</th></tr>{''.join(metrics)}</table>
<p>相对2＋3：{count['improved_by_more_than_10px']}张误差减少超过10px，{count['worsened_by_more_than_10px']}张增加超过10px；{unchanged}张结果相同（1e-8px容差）。视盘坐标全部一致。FOV阈值是项目自定实验指标，不是课程规定的达标线。这些图此前已查看，本次是同图回归，不能视为未见独立测试。</p>
<img src="comparison.png" alt="累计误差和逐图差异">
<h2>如何理解结果</h2>
<p>血管弓先改变了粗候选的位置，后续暗区搜索是局部且带回退的；初始点变化可能落到不同暗区或触发不同回退。原位置回归也已经补偿部分系统偏差。因此阶段数量更多，并不意味着每张图或每项指标都会更好。这是对算法相互作用的解释，不代表已经逐图确认所有退化原因。</p>
<p><a href="../comparison_123/index.html">2＋3与三项组合逐图左右对照，含改善与退化</a> · <a href="../validation_123/index.html">三项组合全部标记图</a> · <a href="development_oof.json">开发折外预测</a> · <a href="verification.json">全部413张核对与完整流程抽查</a></p>
<p>推理只读取图像，不读取人工点或图像编号。方向证据不足时回退v3粗定位；选定的直接串联在这些图上与2＋3完全一致。83张开发图的最终拟合输出不是折外成绩。</p>
<pre>python -m retina_centers evaluate --split validation --fovea-method triple --output results/current_triple
# Python接口
from retina_centers import TripleCenterDetector
result = TripleCenterDetector().detect(image)</pre>
<p>默认检测仍使用2＋3。全部数据、原模型和历史输出均保留。源码中的 check_triple_combination.py、report_triple_combination.py 可复现选型、评估和核对。</p></html>'''
    (output/'index.html').write_text(page,encoding='utf8')
    print('Created',output/'index.html',flush=True)


if __name__=='__main__':main()
