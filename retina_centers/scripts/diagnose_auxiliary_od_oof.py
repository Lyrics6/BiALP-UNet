"""Check the frozen ensemble's auxiliary OD head on the existing 83 OOF images."""
from pathlib import Path
from types import SimpleNamespace
import csv,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from diagnose_od_dependency import raw_maps,stats,OUTPUT
from retina_centers.detector import read_image
from retina_centers.heatmap_fusion import heatmap_point
from retina_centers.heatmap_model import FoveaHeatmapNet
from retina_centers.reporting import write_csv


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4)
    rows=list(csv.DictReader((ROOT/'data/idrid/annotations.csv').open(encoding='utf-8-sig')))
    dev={r['image_id']:r for r in rows if r['split']=='development'}
    baseline={r['image_id']:r for r in csv.DictReader((ROOT/'results/development_v3/predictions.csv').open(encoding='utf-8-sig'))}
    config=json.loads((ROOT/'retina_centers/models/fovea_heatmap_fusion_v1/config.json').read_text(encoding='utf8'))
    fold_config=json.loads((ROOT/'work/heatmap_v1/training_config.json').read_text(encoding='utf8'))
    assert set(dev)==set(config['training_ids'])==set(fold_config['training_ids']) and len(dev)==83
    records=[];payloads=[]
    for fold in range(5):
        ids=[n for n,f in zip(fold_config['training_ids'],fold_config['fold_ids']) if f==fold];models={}
        for name,folder in [('a','heatmap_v1'),('b','heatmap_fusion_v1')]:
            path=ROOT/f'work/{folder}/cv/fold_{fold}'
            split=json.loads((path/'split.json').read_text(encoding='utf8'))
            assert set(split['held_out_ids'])==set(ids)
            assert not set(ids)&set(split['training_ids']) and set(ids)|set(split['training_ids'])==set(dev)
            state=torch.load(path/f'epoch_{config["epoch"]:03d}.pt',map_location='cpu',weights_only=True)
            model=FoveaHeatmapNet().cuda().eval();model.load_state_dict(state['state_dict']);models[name]=model
        detector=SimpleNamespace(config=config,models=models,device=torch.device('cuda'))
        for name in ids:
            r=dev[name];a=baseline[name];image=read_image(ROOT/'data/idrid'/r['image_path'])
            maps,geo=raw_maps(detector,image);point=heatmap_point(maps[1],geo)
            gt=np.array([float(r['od_x']),float(r['od_y'])]);old=np.array([float(a['od_x']),float(a['od_y'])])
            record=dict(image_id=name,fold=fold)
            for key,p in [('old_od',old),('aux_od',point)]:
                error=float(np.linalg.norm(p-gt))
                record.update({key+'_x':float(p[0]),key+'_y':float(p[1]),key+'_error_px':error,
                               key+'_error_fov':error/float(a['estimated_fov_diameter']),
                               key+'_error_diagonal':error/np.hypot(*geo['original_size'])})
            records.append(record);payloads.append(dict(image_id=name,fold=fold,old_od=old.tolist(),aux_od=point.tolist(),manual_od=gt.tolist()))
        del detector,models;torch.cuda.empty_cache();print('Auxiliary OD OOF fold',fold,'complete',flush=True)
    assert len(records)==83 and {r['image_id'] for r in records}==set(dev)
    write_csv(OUTPUT/'aux_od_oof.csv',records)
    (OUTPUT/'aux_od_oof.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in payloads),encoding='utf8')
    scores={key:stats(records,key) for key in ['old_od','aux_od']}
    summary=dict(samples=83,cv_folds=5,all_ids_held_out_from_both_models=True,metrics=scores,
                 configuration_hash=config['config_sha256_without_self'],production_modified=False,
                 selection_caution='Ensemble/checkpoint selected earlier using fovea OOF; fixed auxiliary OD head diagnostic, not unbiased external evidence',
                 fovea_prior_caution='No production OD replacement or neural-OD-specific fovea prior selection performed')
    (OUTPUT/'aux_od_oof_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    table=''.join(f'<tr><td>{key}</td><td>{s["mean_px"]:.2f}</td><td>{s["median_px"]:.2f}</td><td>{s["p90_px"]:.2f}</td><td>{s["max_px"]:.2f}</td><td>{s["success_at_0.05_fov"]:.1%}</td></tr>' for key,s in scores.items())
    page=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>辅助视盘头的开发折外诊断</title><style>body{{max-width:1000px;margin:32px auto;padding:0 20px;font:16px/1.7 "Microsoft YaHei",sans-serif}}td,th{{padding:10px;border-bottom:1px solid #ddd}}table{{border-collapse:collapse}}</style><h1>辅助视盘头的83张开发折外诊断</h1><p>old_od：现有亮度、类圆形及粗血管汇聚视盘检测；aux_od：当前双模型及翻转融合的辅助视盘热图，直接解码，不使用人工视盘或位置先验。每张图均未参与对应的两个模型训练。沿用原五折与已固定的组合，没有重训或新增调参。</p><table><tr><th>方法</th><th>均值px</th><th>中位px</th><th>P90px</th><th>最大px</th><th>≤5% FOV</th></tr>{table}</table><p>这为后续改善视盘提供依据，但正式视盘输出尚未替换；使用网络视盘的黄斑位置先验仍需在开发折外数据上重新校准并评价。当前组合和轮数此前已利用黄斑折外分数选型，不能把本表称为无偏外部效果。</p><p><a href="aux_od_oof.csv">逐图结果</a> · <a href="aux_od_oof_summary.json">统计及检查</a> · <a href="index.html">视盘误差对黄斑的影响</a></p></html>'
    (OUTPUT/'aux_od_oof.html').write_text(page,encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
