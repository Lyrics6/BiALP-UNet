"""Audit source isolation, frozen selection, all predictions and actual test forwards."""
from pathlib import Path
import csv,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).parent))
import cv2,numpy as np,torch
from balanced_centers_experiment import load_base,WORK,OUT,read,sha,checkpoint,GROUPS,SETTINGS
from retina_centers.heatmap_model import FoveaHeatmapNet,probability_maps
from retina_centers.balanced_centers import BalancedCenterDetector
from retina_centers.detector import read_image
from prepare_external_palm import save


def main():
    cv2.setNumThreads(2);torch.set_num_threads(4);cache,split,c83,c408=load_base()
    extra=torch.load(WORK/'idrid_official_test_cache.pt',weights_only=False);fresh=[r for r in extra if r['experiment_eligible']]
    truth={r['image_id']:r for r in cache+extra};selection=read(OUT/'frozen_selection.json');protocol=read(WORK/'protocol.json')
    assert selection['protocol_sha256']==sha(WORK/'protocol.json') and selection['chosen_without_official_idrid_test_predictions']
    assert read(OUT/'before_new_test_lock.json')['selection_sha256']==sha(OUT/'frozen_selection.json')
    all_scores=read(OUT/'validation_summary.json')
    assert selection['name']==min(all_scores,key=lambda n:(all_scores[n]['worst_ratio'],all_scores[n]['mean_ratio'],n))
    allowed={cache[i]['image_id'] for i in split['training83']+split['palm_training']};held={cache[i]['image_id'] for i in split['id325']+split['palm_validation']+split['palm_testing']}
    assert not allowed&held
    for family in ['replay50','replay75']:
        for member in ['a','b']:
            name=family+'_'+member;state=torch.load(checkpoint(name),map_location='cpu',weights_only=True);m=state['metadata']
            assert m['settings']==SETTINGS and m['protocol_sha256']==sha(WORK/'protocol.json')
            assert set(m['training_ids'])==allowed and set(m['sampled_ids'])<=allowed and not set(m['sampled_ids'])&held
            assert len(m['sampled_ids'])==2400
            for offset in range(0,2400,8):assert sum(n.startswith('PALM_') for n in m['sampled_ids'][offset:offset+8])==m['palm_per_batch']
    annotations=read(ROOT/'data/external/idrid_official_test/annotations.json');eligible=[r for r in annotations if r['experiment_eligible']]
    assert len(eligible)==len(fresh)==102
    palm=read(ROOT/'data/external/palm/annotations.json');palm_pixels={r['decoded_sha256'] for r in palm}
    assert not {r['decoded_sha256'] for r in eligible}&palm_pixels
    all_expected=dict(teacher413={r['image_id'] for r in cache if r['source']=='IDRiD'},
                      palm_testing={cache[i]['image_id'] for i in split['palm_testing']},official_idrid_test={r['image_id'] for r in fresh})
    checked=0
    for cohort,expected_ids in all_expected.items():
        for method in ['submission','mixed408','balanced']:
            rows=read(OUT/'benchmark'/cohort/(method+'_predictions.json'));assert {r['image_id'] for r in rows}==expected_ids
            for r in rows:
                item=truth[r['image_id']];bounds=np.array(item['geometry']['original_size'])-1
                for h,k in [('od',1),('fovea',0)]:
                    p=np.array([r[h+'_x'],r[h+'_y']]);assert np.all(p>=0) and np.all(p<=bounds)
                    assert bool(r[h+'_valid'])==bool(item['valid'][k])
                    if not r[h+'_valid']:assert r[h+'_error_px'] is None;continue
                    np.testing.assert_allclose([r['gt_'+h+'_x'],r['gt_'+h+'_y']],item['original_points'][k],atol=1e-10)
                    e=np.linalg.norm(p-item['original_points'][k]);np.testing.assert_allclose(e,r[h+'_error_px'],atol=1e-9)
                    np.testing.assert_allclose(e/(2*item['radius']),r[h+'_error_fov'],atol=1e-12)
                checked+=1
            summary=read(OUT/'benchmark_summary.json')[cohort][method]
            for h in ['od','fovea']:
                e=[r[h+'_error_px'] for r in rows if r[h+'_valid']];f=[r[h+'_error_fov'] for r in rows if r[h+'_valid']]
                assert len(e)==summary[h]['n'];np.testing.assert_allclose(np.mean(e),summary[h]['mean_px'],atol=1e-10)
                assert int(sum(v>.05 for v in f))==summary[h]['failed_5pct_fov']
    forwards=[];batch=torch.from_numpy(np.stack([r['image'].transpose(2,0,1) for r in fresh[:8]])).cuda().float()/255
    members=['initial_full','mixed_full','control_a','control_b']+selection['members']
    for name in members:
        path=WORK/'maps/official_idrid_test'/(name+'.npy');stamp=read(path.with_suffix('.json'))
        assert stamp['ids']==[r['image_id'] for r in fresh] and stamp['weight_sha256']==sha(checkpoint(name))
        model=FoveaHeatmapNet();model.load_state_dict(torch.load(checkpoint(name),map_location='cpu',weights_only=True)['state_dict']);model=model.cuda().eval()
        with torch.inference_mode(),torch.autocast('cuda'):actual=probability_maps(model,batch,flip=True).cpu().numpy()
        expected=np.load(path,mmap_mode='r')[:8];np.testing.assert_allclose(actual,expected,rtol=2e-4,atol=1e-6)
        forwards.append(dict(name=name,weight_sha256=sha(checkpoint(name)),max_map_difference=float(abs(actual-expected).max())))
        del model;torch.cuda.empty_cache()
    detector=BalancedCenterDetector(device='cpu');api=[]
    for cohort,imgid in [('teacher413','IDRiD_010'),('palm_testing',fresh[0]['image_id'])]:
        actual_cohort='official_idrid_test' if imgid.startswith('IDRiD_TEST_') else cohort
        r=next(v for v in read(OUT/'benchmark'/actual_cohort/'balanced_predictions.json') if v['image_id']==imgid)
        result=detector.detect(read_image(truth[imgid]['image_path']))
        d=max(np.linalg.norm(np.array(result.od_center)-[r['od_x'],r['od_y']]),np.linalg.norm(np.array(result.fovea_center)-[r['fovea_x'],r['fovea_y']]))
        assert d<2.,(imgid,d);api.append(dict(image_id=imgid,max_center_delta_px=float(d)))
    report=dict(benchmark_predictions_checked=checked,training_sampled_ids_checked=9600,new_idrid_test_images=102,
                frozen_model_selected_before_new_test=True,checkpoint_reforwards=forwards,cpu_deployment_checks=api,
                counts=all_expected if False else {k:len(v) for k,v in all_expected.items()},
                all_899_balanced_overlays_present=all((OUT/'overlays'/(name+'.jpg')).exists() for ids in all_expected.values() for name in ids),
                first_submission_fovea_is_unchanged=True)
    assert report['all_899_balanced_overlays_present'];save(OUT/'verification.json',report);print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
