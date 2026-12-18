"""Verify saved fold weights, held-out inference, labels and all stage exports."""
from pathlib import Path
import csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from stepwise_experiment import load,WORK,OUTPUT,SETTINGS,infer_global
from retina_centers.heatmap_model import FoveaHeatmapNet,probability_maps
from retina_centers.stepwise_models import VesselCenterNet,LocalFoveaNet
from retina_centers.stepwise_data import sample_patch,from_patch
from retina_centers.heatmap_geometry import decode_heatmaps
from retina_centers.heatmap_fusion import heatmap_point
from retina_centers.heatmap_anatomy import regularize_heatmap
from retina_centers.detector import read_image


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4);plan,cache=load();indices={v['image_id']:i for i,v in enumerate(cache)}
    audits=[];model_records=[];cards=[];diagnostic=OUTPUT/'local_audit';diagnostic.mkdir(parents=True,exist_ok=True)
    for stage in ['small83','expanded','vessel','local']:
        for fold in range(5):
            part=plan['partitions'][fold];tr=part['small_training'] if stage=='small83' else part['training'];va=part['held_out']
            folder=WORK/stage/f'fold_{fold}';state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
            assert state['training_ids']==[cache[i]['image_id'] for i in tr] and state['settings']==SETTINGS and state['stage']==stage
            assert not set(state['training_ids'])&{cache[i]['image_id'] for i in va}
            records=json.loads((folder/'oof.json').read_text(encoding='utf8'))
            assert {r['image_id'] for r in records}=={cache[i]['image_id'] for i in va}
            r=max(records,key=lambda x:x['fovea_error_px']);i=indices[r['image_id']];item=cache[i]
            model=(LocalFoveaNet if stage=='local' else VesselCenterNet if stage=='vessel' else FoveaHeatmapNet)().cuda().eval();model.load_state_dict(state['state_dict'])
            if stage=='local':
                source=json.loads((WORK/f'vessel/fold_{fold}/oof.json').read_text(encoding='utf8'))
                previous=next(v for v in source if v['image_id']==r['image_id'])
                np.testing.assert_array_equal(r['coarse_fovea_center'],previous['fovea_center']);np.testing.assert_array_equal(r['od_center'],previous['od_center'])
                image=cv2.cvtColor(read_image(item['image_path']),cv2.COLOR_BGR2RGB)
                patch,geo=sample_patch(image,previous['fovea_center'],item['radius']*.4,384)
                batch=torch.from_numpy(patch.transpose(2,0,1).copy()).unsqueeze(0).cuda().float()/255
                with torch.inference_mode(),torch.autocast('cuda'):heat=probability_maps(model,batch,flip=True)[0,0].cpu().numpy()
                point=from_patch(decode_heatmaps(heat,384)[0],geo);w,h=item['geometry']['original_size'];point=np.clip(point,[0,0],[w-1,h-1])
                from retina_centers.stepwise_data import to_patch
                from retina_centers.detector import write_image
                canvas=cv2.cvtColor(patch,cv2.COLOR_RGB2BGR)
                for original,color,marker in [(item['original_points'][0],(70,255,70),cv2.MARKER_CROSS),
                                              (point,(255,220,0),cv2.MARKER_TILTED_CROSS)]:
                    pos=tuple(np.round(to_patch(original,geo)).astype(int));cv2.drawMarker(canvas,pos,color,marker,18,2,cv2.LINE_AA)
                write_image(diagnostic/f'{r["image_id"]}.jpg',canvas)
                cards.append(f'<figure><img src="{r["image_id"]}.jpg"><figcaption>{r["image_id"]} / fold{fold}：局部阶段黄斑误差{r["fovea_error_px"]:.1f}px</figcaption></figure>')
            else:
                all_ids=sorted(set(tr+va));position=all_ids.index(i);block=all_ids[(position//8)*8:(position//8)*8+8]
                maps=infer_global(model,cache,block,stage=='vessel')[i];od=heatmap_point(maps[1],item['geometry'])
                prior=json.loads((folder/'prior.json').read_text(encoding='utf8'));assert prior['training_count']==len(tr)
                point=heatmap_point(regularize_heatmap(maps[0],item['geometry'],od,item['radius'],prior,.5),item['geometry'])
                np.testing.assert_allclose(od,r['od_center'],rtol=0,atol=.001)
            np.testing.assert_allclose(point,r['fovea_center'],rtol=0,atol=.001)
            audits.append(dict(stage=stage,fold=fold,image_id=r['image_id'],held_out=True,image_only_inference_matches=True,tolerance_px=.001))
            model_records.append(dict(stage=stage,fold=fold,training_count=len(tr),held_out_count=len(va),checkpoint_sha256=hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()))
            del model,state;torch.cuda.empty_cache();print('Verified held-out inference',stage,fold,r['image_id'],flush=True)
    exports=0
    for stage in ['small83','expanded','vessel','local','local_half']:
        folder=OUTPUT/stage;rows=list(csv.DictReader((folder/'predictions.csv').open(encoding='utf-8-sig')))
        payload={r['image_id']:r for r in map(json.loads,(folder/'predictions.jsonl').read_text(encoding='utf8').splitlines())}
        assert len(rows)==len(payload)==408 and {r['image_id'] for r in rows}==set(plan['canonical_ids'])
        for r in rows:
            p=payload[r['image_id']];item=cache[indices[r['image_id']]]
            for key,j in [('od',1),('fovea',0)]:
                point=np.array([float(r[key+'_x']),float(r[key+'_y'])]);gt=item['original_points'][j]
                np.testing.assert_array_equal(point,p[key+'_center']);np.testing.assert_array_equal(gt,[float(r['gt_'+key+'_x']),float(r['gt_'+key+'_y'])])
                np.testing.assert_allclose(np.linalg.norm(point-gt),float(r[key+'_error_px']),atol=1e-8)
                np.testing.assert_allclose(float(r[key+'_error_px'])/(2*item['radius']),float(r[key+'_error_fov']),atol=1e-12)
        exports+=len(rows)
    # Earlier production weights and default source remain intact throughout the experiment.
    old=json.loads((ROOT/'retina_centers/models/neural_centers_v1/provenance.json').read_text(encoding='utf8'))
    for path,h in old['model_files_sha256'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==h
    result=dict(unique_images=408,exports_checked=exports,checkpoints_checked=20,all_fold_weights_match_recorded_training_ids=True,
                held_out_inference_audits=audits,checkpoints=model_records,canonical_labels_unchanged=True,
                old_production_weights_unchanged=True,exact_duplicate_groups=len(plan['duplicates']),
                evaluation='OOF predictions on reviewed cohort; no independent external test; no patient identifiers')
    (OUTPUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    (diagnostic/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>局部阶段实际裁剪核对</title><style>body{max-width:1100px;margin:30px auto;font:16px/1.7 sans-serif}figure{display:inline-block;width:45%;margin:2%}img{max-width:100%}</style><h1>局部阶段实际裁剪核对</h1><p>每折选择局部误差最大的一张图，裁剪中心来自未训练本图的粗模型。绿色＋为人工点，青色×为局部预测，人工点只在预测后画出。</p>'+''.join(cards)+'</html>',encoding='utf8')
    print('Verified',exports,'exports and20 actual held-out model inferences',flush=True)


if __name__=='__main__':main()
