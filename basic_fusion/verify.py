"""Cross-check release, aligned artifacts, controls, scores and the live raw-image smoke test."""
from upstream_adapter import verify_assets,MANIFEST,Upstream
from stages import *
from examples import check_coordinates
from calibrate import full
from calibration import settings,score_maps
from collections import Counter
import experiment as ex
import inspect

def main():
    stamp=verify_assets(True)
    assert inspect.signature(Upstream).parameters['mode'].default=='full'
    assert sha(BASIC/'frozen_manifest.json')==stamp['basic']['basic_v6/frozen_manifest.json']
    check_coordinates()
    protocol=get(RUN/'protocol.json')
    rows=cases()
    assert protocol['rows']==[dict(id=r['image_id'],sha=r['sha256'],role=r['role']) for r in rows]
    assert len(set(r['sha256'] for r in rows))==221
    score_lock=get(RUN/'score_lock.json')
    for path,sig in score_lock['files'].items():assert sha(PROJECT/path)==sig
    n=Counter()
    stats={}
    for r in rows:
        id=r['image_id']
        assert r['sha256']==sha(r['image_path'])
        data,d=prepared(r,['matrix','centers','fov'])
        coord=choose(d)
        assert np.array_equal(data['centers'],coord)
        assert np.allclose(coord@data['matrix'][:2,:2].T+data['matrix'][:2,2],TARGET,atol=1e-7,rtol=0)
        info=RUN/'raw'/id/'quality.json'
        meta=get(info)
        assert meta['identity']==identity(r) and sha(info.with_name('features.npz'))==meta['archive']
        assert np.array_equal(meta['details']['adjustment_matrix'],np.eye(3))
        assert np.array_equal(meta['details']['centers']['corrected'],coord)
        if r['role'] not in ('normal_calibration','geometry_example'):
            assert score_lock['predictions'][id]==sha(info)
        n[r['role']]+=1
        group=stats.setdefault(r['role'],dict(high_risk=0,additional=0,moved=0,review=0))
        group['high_risk']+=int(d['risk'][1]>=.5)
        group['additional']+=int(d['status']!='retain')
        group['moved']+=int(np.linalg.norm(coord-d['original'])>1e-6)
        group['review']+=int(d['stage']['review'])
    smoke=RUN/'smoke081'
    demo=get(smoke/'metadata.json')
    assert demo['center_mode']=='full' and demo['proposal_applied'] and demo['center_decision']['status']=='review_only'
    assert demo['basic_manifest_sha256']==sha(MANIFEST) and demo['stages_sha256']==sha(smoke/'stages.npz')
    row=next(r for r in rows if r['image_id']=='teacher_081')
    assert demo['source_sha256']==row['sha256']
    batch,_=prepared(row)
    with np.load(smoke/'stages.npz') as z:
        for k in ('centers','matrix','fov','normalized','filled','repair_mask','vessel_mask'):
            assert np.array_equal(z[k],batch[k]),k
    raw=read_new(row)
    scores,thresholds=score_maps(raw,settings())
    with np.load(smoke/'pca/scores.npz') as z:
        diff=float(abs(z['both'][raw['fov']]-scores['both']).max())
        mismatches=int(((z['both'][raw['fov']]>thresholds['both'])!=(scores['both']>thresholds['both'])).sum())
        assert diff<.001 and mismatches==0,(diff,mismatches)
    target=RUN/'results'
    results=get(target/'per_photo.json')
    assert len(results)==152 and set(r['id'] for r in results)==set(score_lock['predictions'])
    assert len(get(target/'stress.json')['rows'])==96
    assert len(get(RUN/'examples/summary.json'))==5
    cal=get(RUN/'calibration.json')
    assert not (set(cal['identity'])&set(score_lock['predictions']))
    old=get(STAGES/'results/verification.json')
    for path,expected in old['receipts'].items():assert sha(STAGES/path)==expected,path
    files=[target/n for n in ['per_photo.csv','per_photo.json','summary.json','stress.json']]+[HOME/'centers_413.csv',
       RUN/'protocol.json',RUN/'score_lock.json',RUN/'examples/summary.json',RUN/'calibration.json',smoke/'metadata.json']
    report=dict(default='full',manifest=sha(MANIFEST),controls_verified=4,teacher_records=413,unique_teacher=408,
       rerun=dict(n=len(rows),roles=dict(n),centers=stats,all_transforms_verified=True,duplicate_adjustments=0),
       paired=152,calibration_overlap=0,stress_trials=96,smoke081=dict(applied=True,raw_to_canvas_match=True,
       max_score_difference=diff,different_candidate_pixels=mismatches),assets=ex.verify_frozen(),
       receipts={str(f.relative_to(HOME)):sha(f) for f in files})
    save(HOME/'verification.json',report)
    print('Verified',n,'081',report['smoke081'],stats)
if __name__=='__main__':main()
