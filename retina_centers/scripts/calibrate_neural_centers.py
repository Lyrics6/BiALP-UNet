"""Calibrate fovea priors around neural OD using development folds only."""
from pathlib import Path
import json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from train_fovea_heatmap import cached_development,save
from retina_centers.neural_centers import predict_maps,estimate_field,MODEL_DIR
from retina_centers.fused_fovea import FusedHeatmapCenterDetector
from retina_centers.heatmap_model import FoveaHeatmapNet
from retina_centers.heatmap_fusion import heatmap_point
from retina_centers.heatmap_anatomy import fit_anatomy,regularize_heatmap
from retina_centers.detector import read_image

WORK=ROOT/'work/neural_centers_v1'
STRENGTHS=[0.,.25,.5,1.]


def scores(errors):
    a=np.asarray(errors)
    return dict(mean_px=float(a.mean()),median_px=float(np.median(a)),p90_px=float(np.percentile(a,90)),max_px=float(a.max()))


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4)
    rows,cache=cached_development()
    assignment=json.loads((ROOT/'work/heatmap_v1/training_config.json').read_text(encoding='utf8'))
    ensemble=FusedHeatmapCenterDetector();base=ensemble.config
    assert base['members']==[['a',512,False],['b',512,False],['a',512,True],['b',512,True]]
    assert [r['image_id'] for r in rows]==assignment['training_ids']==base['training_ids']
    folds=np.array(assignment['fold_ids']);radii=[]
    for r in rows:radii.append(estimate_field(read_image(ROOT/'data/idrid'/r['image_path']))[0])
    save(WORK/'plan.json',dict(training_ids=base['training_ids'],strengths=STRENGTHS,selection='lowest development OOF fovea mean; tie lower p90',
                             optic_disc='fused channel1, same frozen networks and flip ensemble',
                             calibration='Each outer-fold prior fits only its training images and OD predictions from that same fold model; final prior fits final models on all83',
                             no_regression_labels_for_selection=True))
    errors={s:[] for s in STRENGTHS};records=[];fold_priors=[];od_errors=[]
    for fold in range(5):
        models={};training=set(np.flatnonzero(folds!=fold).tolist());held=set(np.flatnonzero(folds==fold).tolist())
        for name,folder in [('a','heatmap_v1'),('b','heatmap_fusion_v1')]:
            directory=ROOT/f'work/{folder}/cv/fold_{fold}'
            split=json.loads((directory/'split.json').read_text(encoding='utf8'))
            assert set(split['training_ids'])=={rows[i]['image_id'] for i in training}
            assert set(split['held_out_ids'])=={rows[i]['image_id'] for i in held}
            model=FoveaHeatmapNet().to(ensemble.device).eval()
            state=torch.load(directory/f'epoch_{base["epoch"]:03d}.pt',map_location='cpu',weights_only=True)
            model.load_state_dict(state['state_dict']);models[name]=model
        maps=[];ods=[];offsets=[]
        for i,item in enumerate(cache):
            heat,_=predict_maps({512:(item['image'],item['geometry'])},models,base['members'],ensemble.device)
            od=heatmap_point(heat[1],item['geometry']);maps.append(heat);ods.append(od)
            side=1 if od[0]<item['geometry']['original_size'][0]/2 else -1
            offsets.append((item['original_points'][0]-od)*[side,1]/radii[i])
        prior=fit_anatomy(np.array(offsets)[sorted(training)])
        fold_priors.append(dict(fold=fold,prior=prior,training_ids=[rows[i]['image_id'] for i in sorted(training)],held_out_ids=[rows[i]['image_id'] for i in sorted(held)]))
        for i in sorted(held):
            item=cache[i];record=dict(image_id=item['image_id'],fold=fold,od_center=ods[i].tolist(),variants={})
            od_error=float(np.linalg.norm(ods[i]-item['original_points'][1]));record['od_error_px']=od_error;od_errors.append(od_error)
            for strength in STRENGTHS:
                heat=regularize_heatmap(maps[i][0],item['geometry'],ods[i],radii[i],prior,strength)
                point=heatmap_point(heat,item['geometry']);error=float(np.linalg.norm(point-item['original_points'][0]));errors[strength].append(error)
                record['variants'][str(strength)]=dict(point=point.tolist(),error_px=error)
            records.append(record)
        del models,maps;torch.cuda.empty_cache();print('Neural OD calibration fold',fold,'complete',flush=True)
    candidates=[dict(strength=s,**scores(e)) for s,e in errors.items()]
    selected=min(candidates,key=lambda r:(r['mean_px'],r['p90_px']))
    # Match the final-stage model fitting regime using final-model predictions of development images.
    final_offsets=[]
    for i,item in enumerate(cache):
        maps,_=predict_maps({512:(item['image'],item['geometry'])},ensemble.models,base['members'],ensemble.device)
        od=heatmap_point(maps[1],item['geometry']);side=1 if od[0]<item['geometry']['original_size'][0]/2 else -1
        final_offsets.append((item['original_points'][0]-od)*[side,1]/radii[i])
    config=dict(method_version='neural_centers_v1',optic_disc_method='neural_heatmap',
                training_ids=base['training_ids'],training_split='development',ensemble_configuration_hash=base['config_sha256_without_self'],
                members=base['members'],prior=fit_anatomy(final_offsets),prior_strength=selected['strength'],development_scores=candidates,
                selected_oof=selected,od_oof=scores(od_errors),selection='lowest development OOF fovea mean; tie lower p90',
                fov_max_dimension=768,review_spread_fraction_radius=.05,compatibility_od_radius_fraction_fov_radius=.14,
                od_radius_role='Unvalidated compatibility scale; not a segmentation; unused for center localization',
                calibration='Fold-training-only neural OD predictions; final83 final-model neural OD predictions',
                frozen_before_regression=True)
    config['config_sha256_without_self']=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    save(MODEL_DIR/'config.json',config);save(WORK/'oof.json',dict(records=records,scores=candidates,fold_priors=fold_priors))
    print(json.dumps(dict(scores=candidates,selected=selected,od_oof=config['od_oof']),indent=2),flush=True)


if __name__=='__main__':main()
