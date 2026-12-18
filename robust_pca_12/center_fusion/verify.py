from predict import *
def main():
    torch.set_num_threads(2)
    cfg=get(OUT/'input_lock.json')
    for k,expected in cfg['assets'].items():assert sha(PROJECT/k)==expected
    results=get(OUT/'results.json')
    assert results['prediction_sha256']==sha(OUT/'predictions.json')
    predictions=get(OUT/'predictions.json')['rows']
    reference=set(get(OUT/'reference.json')['pseudo_targets'])
    assert len(reference)==369
    files={r['sha']:r for r in info()}
    test=set()
    for sig,a in predictions.items():
        if sig in reference:assert a['status']=='retain'
        if a['status']=='review_only':assert a['previous']==a['auto']
        if a['status']=='retain':assert a['previous']==a['auto']==a['proposed']
        else:test.add(sig)
    assert len(test)==5 and not reference&test
    # Include one stable photo and near misses as negative controls.
    test.update(sorted(reference)[:1])
    test.update(r['image_sha256'] for r in teacher() if r['image_id'] in ['IDRiD_015','IDRiD_096','IDRiD_332'])
    engine=SubmissionCenterDetector(device='cuda')
    experts=[]
    params=load_model()
    record={}
    for sig in sorted(test):
        actual=predict(read_pixels(files[sig]),engine,params,experts)
        expected=predictions[sig]
        delta=max(float(np.linalg.norm(np.array(actual[k])-expected[k])) for k in ['od','previous','auto','proposed'])
        assert actual['status']==expected['status'] and delta<.05,(sig,delta,actual['status'],expected['status'])
        record[sig]=dict(status=actual['status'],max_difference=delta)
        print(sig[:10],actual['status'],delta,flush=True)
    save(OUT/'verified.json',dict(replay=record,predictions=sha(OUT/'predictions.json'),counts=results['summary']['remaining'],
        code={f.name:sha(f) for f in OUT.glob('*.py')}))
if __name__=='__main__':main()
