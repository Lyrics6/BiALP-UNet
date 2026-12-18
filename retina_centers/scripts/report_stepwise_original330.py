"""Restore original330 IDs for paired regression with canonical OOF predictions."""
from pathlib import Path
import csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from retina_centers.reporting import write_csv,error_statistics


def read(path):return list(csv.DictReader(path.open(encoding='utf-8-sig')))


def main():
    source=ROOT/'results/stepwise_v1';output=source/'original330';output.mkdir(exist_ok=True)
    original=read(ROOT/'results/validation_neural_centers_v1/predictions.csv')
    truth={r['image_id']:r for r in read(ROOT/'data/idrid/annotations.csv')}
    plan=json.loads((ROOT/'work/stepwise_v1/plan.json').read_text(encoding='utf8'))
    aliases={n:n for n in plan['canonical_ids']}
    for group in plan['duplicates']:
        for name in group['members']:
            aliases[name]=group['canonical']
            a=ROOT/'data/idrid'/truth[name]['image_path'];b=ROOT/'data/idrid'/truth[group['canonical']]['image_path']
            assert hashlib.sha256(a.read_bytes()).digest()==hashlib.sha256(b.read_bytes()).digest()
    names={'previous':'原默认双模型（仍为默认）','expanded':'新实验：扩大训练样本','vessel':'新实验：再加血管分支',
           'local':'新实验：再加局部精定位','local_half':'新实验：局部点混合50%'}
    methods={'previous':original};comparisons=[]
    for stage in ['expanded','vessel','local','local_half']:
        predictions={r['image_id']:r for r in read(source/stage/'predictions.csv')};rows=[]
        for old in original:
            n=old['image_id'];p=predictions[aliases[n]];t=truth[n];row=dict(p)
            row.update(image_id=n,canonical_prediction_id=aliases[n],original_image_path=t['image_path'],
                       prediction_role='outer_fold_held_out; not final_all408_model',overlay_path='../'+stage+'/'+p['overlay_path'])
            for key in ['od','fovea']:
                gt=np.array([float(t[key+'_x']),float(t[key+'_y'])]);point=np.array([float(p[key+'_x']),float(p[key+'_y'])])
                e=float(np.linalg.norm(point-gt));row.update({key+'_error_px':e,key+'_error_fov':e/float(p['estimated_fov_diameter']),
                                key+'_error_diagonal':e/np.hypot(float(p['width']),float(p['height'])),
                                'gt_'+key+'_x':gt[0],'gt_'+key+'_y':gt[1]})
            rows.append(row);comparisons.append(dict(image_id=n,method=stage,canonical_prediction_id=aliases[n],fold=p['fold'],
                previous_error_px=float(old['fovea_error_px']),new_error_px=row['fovea_error_px'],
                improvement_px=float(old['fovea_error_px'])-row['fovea_error_px']))
        assert len(rows)==330 and {r['image_id'] for r in rows}=={r['image_id'] for r in original}
        methods[stage]=rows;write_csv(output/f'{stage}_predictions.csv',rows)
    write_csv(output/'paired_changes.csv',comparisons)
    stats={key:error_statistics(rows,'fovea') for key,rows in methods.items()}
    summary=dict(samples=330,metrics=stats,original_default_unchanged=True,
                 aliases=[dict(image_id=r['image_id'],canonical=aliases[r['image_id']]) for r in original if r['image_id']!=aliases[r['image_id']]],
                 duplicate_policy='Retain original330 IDs and their original manual points; byte-identical copies reuse canonical OOF point, not a new model inference',
                 caveat='Original079 duplicates old training279; use common325 clean subset in parent report as supplementary control',
                 evaluation='Same reviewed cohort, old fixed83 dual model vs new outer-fold model; not independent external testing',
                 final_model_warning='The separately fitted all408 model is not the source of the new scores')
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    table=[]
    for key,s in stats.items():
        count=sum(float(r['fovea_error_fov'])>.05 for r in methods[key])
        table.append(f'<tr><td>{names[key]}</td><td>{s["mean_px"]:.2f}</td><td>{s["median_px"]:.2f}</td><td>{s["p90_px"]:.2f}</td><td>{s["max_px"]:.2f}</td><td>{s["success_at_0.05_fov"]:.2%}</td><td>{count}</td></tr>')
    links=''.join(f'<li><a href="{stage}_predictions.csv">{names[stage]}逐图坐标与误差</a></li>' for stage in ['expanded','vessel','local','local_half'])
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>原330张黄斑配对结果</title><style>body{{max-width:1200px;margin:32px auto;padding:0 24px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#243044}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}</style><h1>原330个编号的黄斑配对结果</h1><p>原默认方法及其330张结果没有被替换。本页把新实验的折外预测恢复到原330个编号，使用各编号原有人工点重新计算误差，便于看同一批图片发生了什么变化。</p><table><tr><th>方法</th><th>均值px</th><th>中位px</th><th>P90px</th><th>最大px</th><th>≤5% FOV</th><th>&gt;5%张数</th></tr>{''.join(table)}</table><p>原330张中，327与028、333与045、375与073、391与021的图像内容完全相同，因此这4个副本复用同图的折外预测，人工点仍按各编号原值计算，没有复制真值或重新调整坐标。079还与旧训练图279重复，因此父报告另提供排除训练重叠和内部重复后的325张对照。</p><p>新分数来自没有训练过对应图片的五个留出模型，不是用最终训练了全部408张的实验模型重新测330张。旧模型是83张训练的双模型，新实验每折326/327张训练且为单模型＋翻转；这是整体方案的同图回归比较。拆分步骤贡献请看父报告相同五折的408张对照。</p><p><a href="summary.json">统计及恢复规则</a> · <a href="paired_changes.csv">每图误差变化</a> · <a href="../index.html">完整分步报告</a></p><ul>{links}</ul></html>'''
    (output/'index.html').write_text(page,encoding='utf8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
