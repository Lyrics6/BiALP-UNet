"""Frozen-model regional fusion; dev selection precedes confirmation scoring."""
import os
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import hashlib
import json
import sys
import time
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / 'lesion_extension'))
from methods import Method, data, digest, module, read, MODELS

PCA = IRB = PREPROCESS = None
CACHE_VERSION = 'frozen_source96_he775_irb_q995_v1'
RULE_NAMES = ['pca','he','paper4','baseline','union','supported','bright3','bright6','bright3_supported','consensus','consensus_bright3']


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    temporary.replace(path)


def verify_frozen():
    results = {}
    for root, filename in [(PROJECT / 'basic_v6', 'frozen_manifest.json'),
                           (PROJECT / 'lesion_extension', 'round1_receipt.json')]:
        entries = read(root / filename)['files']
        errors = [e['path'] for e in entries if digest(root / e['path']) != e['sha256']]
        if errors:
            raise ValueError((filename, errors))
        results[filename] = dict(files=len(entries), all_hashes_match=True, sha256=digest(root / filename))
    return results


def initialize():
    global PCA, IRB, PREPROCESS
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=2)
    PCA, IRB = Method('source_pca96'), Method('paper4')
    PREPROCESS = module('region_frozen_preprocess', PROJECT / 'basic_v6/preprocess.py')


def identity(row):
    return dict(version=CACHE_VERSION, source_sha256=row['sha256'],
                basic_manifest_sha256=digest(PROJECT / 'basic_v6/frozen_manifest.json'),
                pca_sha256=digest(MODELS / 'source_pca96/model.npz'),
                pca_calibration_sha256=digest(MODELS / 'source_pca96/v5_calibration.json'),
                irb_sha256=digest(MODELS / 'paper4/model.npz'),
                irb_calibration_sha256=digest(MODELS / 'paper4/calibration.json'),
                preparation_manifest_sha256=digest(Path(row.get('preparation_manifest',
                    PROJECT / 'lesion_extension/heldout_manifest_v2.json'))))


def cache_one(row):
    start = time.monotonic()
    folder = ROOT / 'predictions' / row['image_id']
    path, meta = folder / 'branches.npz', folder / 'metadata.json'
    expected = identity(row)
    if path.exists() and meta.exists():
        old = read(meta)
        assert old['identity'] == expected and digest(path) == old['cache_sha256']
        return dict(image_id=row['image_id'], retained=True)
    arrays = data(row, ('normalized','filled','fov','vessel_mask','hemorrhage_score','matrix'))
    # No annotation is loaded anywhere in this function.
    result = PCA.model.predict(arrays['normalized'], arrays['fov'], arrays['vessel_mask'])
    paper4 = IRB.raw(row)
    from hemorrhage_v6 import clean_he
    he = clean_he(arrays['hemorrhage_score'], arrays['fov'], .775)
    fov = arrays['fov']
    threshold = read(MODELS / 'paper4/calibration.json')['native_pixel_candidate_threshold']
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pca=result['anomaly_mask'] & fov, he=he & fov,
                        paper4=(paper4['score'] > threshold) & paper4['valid'] & fov,
                        paper4_valid=paper4['valid'] & fov, fov=fov, matrix=arrays['matrix'])
    prepared = Path(row.get('prepared_root', PROJECT / 'lesion_extension/prepared_holdout')) / row['image_id']
    info = read(prepared / 'metadata.json')
    out = dict(image_id=row['image_id'], identity=expected, cache_sha256=digest(path),
               seconds=round(time.monotonic()-start,2), pca_coverage=float(result['coverage']),
               irb_coverage=float(paper4['coverage']), center_review_reasons=info['center_review_reasons'],
               fov_pixels=int(fov.sum()), prediction_uses_no_lesion_labels=True)
    dump(meta, out)
    return out


def branch_masks(row):
    path = ROOT / 'predictions' / row['image_id'] / 'branches.npz'
    meta = read(path.with_name('metadata.json'))
    assert meta['identity'] == identity(row) and meta['cache_sha256'] == digest(path)
    with np.load(path, allow_pickle=False) as archive:
        a = {k: archive[k] for k in archive.files}
    arrays = data(row, ('normalized',))
    pca, he, paper4, fov = [a[k] for k in ('pca','he','paper4','fov')]
    baseline = pca | he
    labels, n = ndi.label(paper4, np.ones((3,3), bool))
    supported = np.zeros(n+1, bool)
    supported[np.unique(labels[ndi.binary_dilation(pca, iterations=3)])] = True
    supported[0] = False
    green = arrays['normalized'][:,:,1].astype(np.float32)
    if not fov.all():
        _, indices = ndi.distance_transform_edt(~fov, return_indices=True)
        green[~fov] = green[tuple(indices[:, ~fov])]
    contrast = green - ndi.gaussian_filter(green, 6)
    sizes = np.bincount(labels.ravel(), minlength=n+1)
    medians = ndi.median(contrast, labels, index=np.arange(1, n+1)) if n else []
    medians = np.r_[-np.inf, medians]
    bright3, bright6 = (sizes >= 3) & (medians >= 3), (sizes >= 3) & (medians >= 6)
    bright3[0] = bright6[0] = False
    pca_labels, pn = ndi.label(pca, np.ones((3,3), bool))
    supported_pca = np.zeros(pn+1, bool)
    evidence = ndi.binary_dilation(paper4, iterations=3) | ~a['paper4_valid']
    supported_pca[np.unique(pca_labels[evidence])] = True
    supported_pca[0] = False
    agreed_pca = supported_pca[pca_labels]
    masks = dict(pca=pca, he=he, paper4=paper4, baseline=baseline,
                 union=baseline|paper4, supported=baseline|supported[labels],
                 bright3=baseline|bright3[labels], bright6=baseline|bright6[labels],
                 bright3_supported=baseline|(bright3 & supported)[labels],
                 consensus=he|agreed_pca|supported[labels],
                 consensus_bright3=he|agreed_pca|(bright3 & supported)[labels])
    for name, mask in masks.items():
        assert not (mask & ~fov).any()
        if name in ('union','supported','bright3','bright6','bright3_supported'):
            assert not (baseline & ~mask).any()
        if name not in ('pca','he','paper4'):
            assert not (he & ~mask).any(), 'Fusion must retain fixed hemorrhage detections'
    return masks, a, meta


def truth(row, matrix, fov):
    global PREPROCESS
    if PREPROCESS is None:
        PREPROCESS = module('region_frozen_preprocess', PROJECT / 'basic_v6/preprocess.py')
    if row.get('annotations'):
        paths = {c: Path(p) for c,p in row['annotations'].items()}
    else:
        gt_root = PROJECT / 'extension_restart_20261211/data_sources/A. Segmentation/2. All Segmentation Groundtruths/b. Testing Set'
        stem = Path(row['image_path']).stem
        paths = {c: next(gt_root.rglob(stem + '_' + c + '.tif'), None) for c in ('MA','HE','EX','SE')}
        paths = {c:p for c,p in paths.items() if p}
    results, outside = {}, 0
    for code, path in paths.items():
        if row.get('annotation_info'):
            assert digest(path) == row['annotation_info'][code]['sha256']
        with Image.open(path) as im:
            binary = np.asarray(im.convert('L')) > 0
        warped = PREPROCESS.warp(Image.fromarray(np.uint8(binary)*255), matrix, (1024,762), True)
        full = np.asarray(warped) > 0
        outside += int((full & ~fov).sum())
        results[code] = full & fov
    return results, outside


def metrics(mask, gt, fov):
    tp, fp, fn = [int(x.sum()) for x in (mask&gt&fov, mask&~gt&fov, ~mask&gt&fov)]
    denominator = 2*tp+fp+fn
    return dict(tp=tp,fp=fp,fn=fn,dice=2*tp/denominator if denominator else 1.,
                recall=tp/(tp+fn) if tp+fn else None,
                precision=tp/max(1,tp+fp),
                fp_per_100k_fov=100000*fp/max(1,int(fov.sum())))


def evaluate_row(row):
    masks, a, meta = branch_masks(row)
    # The complete image-only predictions have already been constructed.
    truths, outside = truth(row, a['matrix'], a['fov'])
    union = np.logical_or.reduce(list(truths.values()))
    baseline = masks['baseline']
    result = dict(image_id=row['image_id'],role=row['role'],gt_pixels=int(union.sum()),
                  gt_outside_aligned_fov=outside, fov_pixels=int(a['fov'].sum()),
                  pca_coverage=meta['pca_coverage'], irb_coverage=meta['irb_coverage'],
                  center_review_reasons=meta['center_review_reasons'], methods={})
    for name, mask in masks.items():
        m = metrics(mask, union, a['fov'])
        m['class_recall'] = {c: float((mask&gt).sum()/gt.sum()) if gt.any() else None for c,gt in truths.items()}
        added, removed = mask&~baseline, baseline&~mask
        m.update(added_tp=int((added&union).sum()), added_fp=int((added&~union).sum()),
                 removed_tp=int((removed&union).sum()), removed_fp=int((removed&~union).sum()))
        result['methods'][name] = m
    return result


def summarize(rows):
    out = {}
    for name in RULE_NAMES:
        values = [r['methods'][name] for r in rows]
        positives = [r['methods'][name]['dice'] for r in rows if r['gt_pixels'] > 0]
        tp,fp,fn = [sum(r[k] for r in values) for k in ('tp','fp','fn')]
        obj = dict(n=len(rows), positive_images=len(positives), empty_truth_images=len(rows)-len(positives),
                   macro_dice=float(np.mean([r['dice'] for r in values])),
                   positive_macro_dice=float(np.mean(positives)) if positives else None,
                   macro_recall=float(np.mean([r['recall'] for r in values if r['recall'] is not None])),
                   macro_precision=float(np.mean([r['precision'] for r in values if r['precision'] is not None])),
                   micro_dice=2*tp/max(1,2*tp+fp+fn), tp=tp,fp=fp,fn=fn,
                   mean_fp_pixels=float(fp/len(rows)),
                   mean_fp_per_100k_fov=float(np.mean([r['fp_per_100k_fov'] for r in values])),
                   class_recall={})
        for code in ('MA','HE','EX','SE'):
            v = [r['class_recall'].get(code) for r in values if r['class_recall'].get(code) is not None]
            obj['class_recall'][code] = dict(n=len(v), recall=float(np.mean(v)) if v else None)
        for k in ('added_tp','added_fp','removed_tp','removed_fp'):
            obj[k] = sum(r[k] for r in values)
        out[name] = obj
    return out


def pool_cache(rows, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        futures = [pool.submit(cache_one, r) for r in rows]
        for i, f in enumerate(as_completed(futures), 1):
            record = f.result()
            if i%4 == 0 or i == len(rows):
                print('PREDICT', i,'/',len(rows),record['image_id'],flush=True)


def evaluate(rows, name, workers):
    target = ROOT / 'results' / (name + '.json')
    if target.exists():
        records = read(target)['rows']
        assert {r['image_id'] for r in records} == {r['image_id'] for r in rows}
        return read(target)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(evaluate_row, r) for r in rows]
        for i,f in enumerate(as_completed(futures),1):
            records.append(f.result())
            if i%10 == 0 or i == len(rows):
                print('EVALUATE', name, i,'/',len(rows),flush=True)
    records.sort(key=lambda r:r['image_id'])
    result = dict(cohort=name, protocol_sha256=digest(ROOT / 'protocol.json'),
                  summary=summarize(records), rows=records)
    dump(target,result)
    flattened = [dict(image_id=r['image_id'], method=n, **{k:v for k,v in m.items() if k!='class_recall'},
                      **{c+'_recall':v for c,v in m['class_recall'].items()}) for r in records for n,m in r['methods'].items()]
    with target.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flattened[0]));writer.writeheader();writer.writerows(flattened)
    return result


def bootstrap(records, selected):
    baseline = np.array([r['methods']['baseline']['dice'] for r in records])
    new = np.array([r['methods'][selected]['dice'] for r in records])
    rng=np.random.default_rng(20261213)
    delta=np.array([(new-baseline)[rng.integers(len(new),size=len(new))].mean() for _ in range(2000)])
    return dict(paired_image_bootstrap=2000, delta_macro_dice=float((new-baseline).mean()),
                ci95=np.quantile(delta,[.025,.975]).tolist(), patient_independence_not_proven=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['cache','select','confirm','historical'])
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--available-only',action='store_true',help='Cache only already prepared photos; never writes a complete marker for a partial cohort')
    args=parser.parse_args()
    frozen=verify_frozen()
    protocol=read(ROOT/'protocol.json')
    rows=protocol['rows']
    if args.stage=='historical':
        assert (ROOT/'selection_lock.json').exists()
        rows=[r for r in read(PROJECT/'lesion_extension/heldout_manifest_v2.json')['rows'] if r['role']=='lesion_test']
        pool_cache(rows,args.workers)
        result=evaluate(rows,'historical27',args.workers)
        selected=read(ROOT/'selection_lock.json')['selected']
        dump(ROOT/'results/historical27_comparison.json',dict(selected=selected,
             baseline=result['summary']['baseline'], fusion=result['summary'][selected],
             scope='Historical comparison only; not new blind test',
             uncertainty=bootstrap(result['rows'],selected)))
    elif args.stage=='cache':
        ready=[r for r in rows if (Path(r['prepared_root'])/r['image_id']/'metadata.json').exists()] if args.available_only else rows
        pool_cache(ready,args.workers)
        all_done=all((ROOT/'predictions'/r['image_id']/'metadata.json').exists() for r in rows)
        dump(ROOT/('cache_complete.json' if all_done else 'cache_partial.json'),dict(n=len(ready), all_done=all_done, frozen=frozen,
                                            protocol_sha256=digest(ROOT/'protocol.json')))
    elif args.stage=='select':
        assert (ROOT/'cache_complete.json').exists()
        result=evaluate([r for r in rows if r['role']=='lesion_dev'],'development',args.workers)
        candidates=protocol['selection_candidates']
        winner=max(candidates,key=lambda n:(result['summary'][n]['macro_dice'],
                   -result['summary'][n]['added_fp']-result['summary'][n]['added_tp']))
        lock=dict(selected=winner, chosen_only_on='80 planned DDR training-split development images after content screen',
                  metric='whole-FOV per-image macro Dice',
                  dev_summary_sha256=digest(ROOT/'results/development.json'),
                  protocol_sha256=digest(ROOT/'protocol.json'),
                  prediction_cache_version=CACHE_VERSION, frozen=frozen,
                  experiment_code_sha256=digest(Path(__file__)),
                  rule_definitions=protocol['rule_definitions'],
                  no_confirmation_or_historical_scores_used=True)
        target=ROOT/'selection_lock.json'
        if target.exists():
            assert read(target)==lock
        else:
            dump(target,lock)
        print('SELECTED',winner,[(n,round(result['summary'][n]['macro_dice'],4)) for n in candidates],flush=True)
    else:
        lock=read(ROOT/'selection_lock.json')
        assert lock['protocol_sha256']==digest(ROOT/'protocol.json')
        assert lock['dev_summary_sha256']==digest(ROOT/'results/development.json')
        assert lock['experiment_code_sha256']==digest(Path(__file__))
        result=evaluate([r for r in rows if r['role']=='lesion_confirm'],'confirmation',args.workers)
        selected=lock['selected']
        dump(ROOT/'results/confirmation_comparison.json',dict(selected=selected,
             baseline=result['summary']['baseline'],fusion=result['summary'][selected],
             uncertainty=bootstrap(result['rows'],selected),
             no_test_reselection=True, selection_lock_sha256=digest(ROOT/'selection_lock.json')))
        print('CONFIRMED',selected,'baseline',result['summary']['baseline']['macro_dice'],
              'fusion',result['summary'][selected]['macro_dice'],flush=True)


if __name__=='__main__':
    main()
