"""Independent annotation/split/error checks plus re-forward all nine checkpoints."""
from pathlib import Path
import json,sys,zipfile
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from external_palm_experiment import load,protocol,OUT,WORK,RECIPES,model_path,sha
from retina_centers.heatmap_model import FoveaHeatmapNet,probability_maps
from retina_centers.external_centers import ExternalCenterDetector
from retina_centers.detector import read_image
from prepare_external_palm import save


def read(path):return json.loads(path.read_text(encoding='utf8'))


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4);cache,split,c83,c408=load();p=protocol(cache,split)
    truth={r['image_id']:r for r in cache};ids={k:{cache[i]['image_id'] for i in v} for k,v in split.items()}
    annotations=read(ROOT/'data/external/palm/annotations.json');palm={r['image_id']:r for r in annotations}
    pixels={k:{palm[name]['decoded_sha256'] for name in ids[k]} for k in ['palm_training','palm_validation','palm_testing']}
    assert not pixels['palm_training']&pixels['palm_validation'] and not pixels['palm_training']&pixels['palm_testing'] and not pixels['palm_validation']&pixels['palm_testing']
    for k in pixels:assert len(pixels[k])==len(ids[k])
    initial83hash={sha(Path(truth[name]['image_path'])) for name in ids['training83']}
    assert not initial83hash&{sha(Path(truth[name]['image_path'])) for name in ids['id325']}
    for member in ['a','b']:
        state=torch.load(model_path('initial_'+member),map_location='cpu',weights_only=True)
        assert set(state['config']['training_ids'])==ids['training83']
    for recipe,members in RECIPES.items():
        for name in members:
            if name.startswith('initial'):continue
            state=torch.load(model_path(name),map_location='cpu',weights_only=True);m=state['metadata']
            allowed=ids['training408' if name.endswith('full') else 'training83']|(ids['palm_training'] if name.startswith('mixed') else set())
            assert set(m['training_ids'])==allowed and set(m['sampled_ids'])<=allowed
            assert m['settings']==p['settings'] and m['protocol_sha256']==sha(WORK/'protocol.json')
            assert len(m['sampled_ids'])==1800
            assert not set(m['training_ids'])&(ids['palm_validation']|ids['palm_testing'])
            if recipe.endswith('83'):assert not set(m['training_ids'])&ids['id325']
            for offset in range(0,1800,6):
                n=sum(name.startswith('PALM_') for name in m['sampled_ids'][offset:offset+6]);assert n==(3 if name.startswith('mixed') else 0)
    # Every exported error is checked against owning annotation coordinates and image bounds.
    checked=0
    for cohort,recipes in [('id325',['baseline83','control83','mixed83']),('id330',['baseline83','control83','mixed83']),
                           ('palm_validation',list(RECIPES)),('palm_testing',list(RECIPES))]:
        for recipe in recipes:
            rows=read(OUT/cohort/(recipe+'_predictions.json'));assert {r['image_id'] for r in rows}==ids[cohort]
            for row in rows:
                item=truth[row['image_id']];bounds=np.array(item['geometry']['original_size'])-1
                for key,head in [('fovea',0),('od',1)]:
                    predicted=np.array(row[key+'_center']);assert np.all(predicted>=0) and np.all(predicted<=bounds)
                    assert row[key+'_valid']==bool(item['valid'][head])
                    if not row[key+'_valid']:assert row[key+'_gt'] is None and row[key+'_error_px'] is None;continue
                    np.testing.assert_allclose(row[key+'_gt'],item['original_points'][head],atol=1e-10)
                    error=np.sqrt(np.sum((predicted-item['original_points'][head])**2))
                    np.testing.assert_allclose(row[key+'_error_px'],error,rtol=0,atol=1e-9)
                    np.testing.assert_allclose(row[key+'_error_fov'],error/(2*item['radius']),rtol=0,atol=1e-12)
                checked+=1
            metrics=read(OUT/'idrid_summary.json')[recipe][cohort] if cohort.startswith('id') else read(OUT/cohort/'summary.json')[recipe]
            for key in ['od','fovea']:
                valid=[r for r in rows if r[key+'_valid']];errors=[r[key+'_error_px'] for r in valid];ratios=np.array([r[key+'_error_fov'] for r in valid])
                assert metrics[key]['n']==len(valid);np.testing.assert_allclose(metrics[key]['mean_px'],np.mean(errors),rtol=0,atol=1e-9)
                assert metrics[key]['failed_5pct_fov']==int(np.sum(ratios>.05))
    # Same batch composition as saved inference, independent model forwards.
    forwards=[];indices=split['palm_testing'][:8]
    batch=torch.from_numpy(np.stack([cache[i]['image'].transpose(2,0,1) for i in indices])).cuda().float()/255
    for name in sorted({m for members in RECIPES.values() for m in members}):
        model=FoveaHeatmapNet();model.load_state_dict(torch.load(model_path(name),map_location='cpu',weights_only=True)['state_dict']);model=model.cuda().eval()
        with torch.inference_mode(),torch.autocast('cuda'):actual=probability_maps(model,batch,flip=True).cpu().numpy()
        expected=np.load(WORK/'maps/palm_testing'/(name+'.npy'),mmap_mode='r')[:8]
        np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=2e-4)
        forwards.append(dict(checkpoint=name,sha256=sha(model_path(name)),max_map_difference=float(np.max(abs(actual-expected)))))
        del model;torch.cuda.empty_cache()
    fusion_checked=0
    for name in ['fusion_0','fusion_25','fusion_50']:
        for cohort in ['id325','id330','palm_testing']:
            records=read(OUT/'fusion'/cohort/(name+'_predictions.json'));assert {r['image_id'] for r in records}==ids[cohort]
            for r in records:
                item=truth[r['image_id']]
                for key,head in [('fovea',0),('od',1)]:
                    if not item['valid'][head]:assert r[key+'_error_px'] is None;continue
                    np.testing.assert_allclose(np.linalg.norm(np.array(r[key+'_center'])-item['original_points'][head]),r[key+'_error_px'],atol=1e-9)
                fusion_checked+=1
    for name,alpha in [('fusion_0',0.),('fusion_25',.25),('fusion_50',.5)]:
        for cohort in ['id330','palm_testing']:
            prefix=WORK/'maps'/cohort
            source={n:np.load(prefix/(n+'.npy'),mmap_mode='r') for n in ['initial_a','initial_b','mixed_a','mixed_b','control_a','control_b',name]}
            for index in [0,len(source[name])-1]:
                expected_fv=(1-alpha)*(source['initial_a'][index,0]+source['initial_b'][index,0])/2+alpha*(source['mixed_a'][index,0]+source['mixed_b'][index,0])/2
                expected_od=(source['control_a'][index,1]+source['control_b'][index,1])/2
                np.testing.assert_allclose(source[name][index,0],expected_fv,atol=1e-10)
                np.testing.assert_allclose(source[name][index,1],expected_od,atol=1e-10)
    # Deployment uses only pixels, with the identical exported mixed_full weight file.
    deployed=ExternalCenterDetector(device='cpu')
    assert deployed.config['weight_sha256']==sha(model_path('mixed_full'))
    expected=next(r for r in read(OUT/'palm_validation/mixed408_predictions.json') if r['image_id']=='PALM_Validation_V0001')
    result=deployed.detect(read_image(Path(expected['image_path'])))
    np.testing.assert_allclose(result.od_center,expected['od_center'],atol=2.)
    np.testing.assert_allclose(result.fovea_center,expected['fovea_center'],atol=2.)
    for filename in ['双中心_最佳均值版_坐标与误差_v1.zip','双中心_PALM外部训练对照_数据包_v1.zip']:
        with zipfile.ZipFile(ROOT/'deliverables'/filename) as z:assert z.testzip() is None
    report=dict(exported_predictions_checked=checked,fusion_predictions_checked=fusion_checked,actual_checkpoints_reforwarded=forwards,
                eligible_split_sizes={k:len(ids[k]) for k in ['palm_training','palm_validation','palm_testing','id325']},
                no_training_evaluation_decoded_pixel_overlap=True,all_training_batches_and_masks_checked=True,deployed_cpu_inference_checked=True,
                initial_weights_unchanged={k:sha(model_path('initial_'+k))==v for k,v in p['initial_hashes'].items()})
    assert all(report['initial_weights_unchanged'].values());save(OUT/'verification.json',report);print(json.dumps(report),flush=True)


if __name__=='__main__':main()
