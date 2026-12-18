"""Content-screen the added photos, then freeze development/confirmation roles."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fingerprint(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((256, 256))
        rgb = np.asarray(im)
    valid = rgb.max(2) > 20
    yy, xx = np.nonzero(valid)
    if len(xx):
        rgb = rgb[yy.min():yy.max()+1, xx.min():xx.max()+1]
    small = np.asarray(Image.fromarray(rgb).convert('L').resize((32, 32), Image.Resampling.BILINEAR), np.float32)
    hashes = []
    for plane in (small, small[:, ::-1]):
        a = dctn(plane, norm='ortho')[:8, :8].ravel()[1:]
        hashes.append(''.join('1' if v else '0' for v in a > np.median(a)))
    return dict(path=str(path), sha256=sha(path), phash=hashes)


def texture(path):
    """Distinguish similar disc/FOV layouts using finer vascular texture."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((256,256))
        rgb = np.asarray(im)
    yy,xx=np.nonzero(rgb.max(2)>20)
    rgb=rgb[yy.min():yy.max()+1,xx.min():xx.max()+1]
    plane=np.asarray(Image.fromarray(rgb).convert('L').resize((128,128),Image.Resampling.BILINEAR),np.float32)
    high=plane-gaussian_filter(plane,3)
    # Exclude the FOV boundary, whose shape is shared by unrelated photographs.
    high=high[12:-12,12:-12]
    high-=high.mean()
    return high / max(float(np.linalg.norm(high)),1e-6)


def texture_similarity(first, second):
    a,b=texture(first),texture(second)
    return max(float((a*b).sum()),float((a[:,::-1]*b).sum()))


def main():
    plan, receipt = read(ROOT / 'download_plan.json'), read(ROOT / 'download_receipt.json')
    assert receipt['files_verified']
    refs_path = ROOT / 'prior_photo_fingerprints.json'
    if not refs_path.exists():
        paths = set()
        for name in ('lesion_extension/protocol_v2.json', 'extension_train_20261212/train_manifest.json'):
            paths |= {r['image_path'] for r in read(PROJECT / name)['rows']}
        for name in ('retina_centers/data/idrid/images', 'retina_centers/data/external/idrid_official_test/images',
                     'retina_centers/data/external/rfmid/images', 'retina_centers/data/external/palm'):
            paths |= {str(p) for p in (PROJECT / name).rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
        paths = sorted(p for p in paths if Path(p).is_file())
        results = []
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, item in enumerate(pool.map(fingerprint, map(Path, paths)), 1):
                results.append(item)
                if i % 400 == 0:
                    print('FINGERPRINT', i, '/', len(paths), flush=True)
        dump(refs_path, results)
    refs = read(refs_path)
    refbits = np.array([[c == '1' for c in r['phash'][0]] for r in refs], bool)
    refsha = {r['sha256'] for r in refs}
    audits, keep, excluded = [], [], []
    new_prints = []
    for item in plan['rows']:
        image_path = ROOT / 'data' / item['image_remote']
        fp = fingerprint(image_path)
        bits = np.array([[c == '1' for c in h] for h in fp['phash']], bool)
        distances = np.min(np.count_nonzero(refbits[:, None, :] != bits[None, :, :], axis=2), axis=1)
        nearest = np.argsort(distances)[:3]
        audit = dict(image=item['stem'], nearest=[dict(path=refs[k]['path'], hamming=int(distances[k])) for k in nearest],
                     exact_sha_match=fp['sha256'] in refsha)
        # Retina-wide disc/FOV appearance alone produces false pHash matches.
        # Require finer vascular-texture agreement before excluding such a match.
        suspects=np.flatnonzero(distances<=6)
        audit['texture_checks']=[dict(path=refs[k]['path'], similarity=texture_similarity(image_path,refs[k]['path'])) for k in suspects]
        audit['excluded'] = bool(audit['exact_sha_match'] or any(x['similarity']>=.85 for x in audit['texture_checks']))
        # Also prevent newly added recodings from crossing dev/confirm.
        for previous, old_role in new_prints:
            distance = min(sum(a != b for a, b in zip(h1, h2)) for h1 in fp['phash'] for h2 in previous['phash'])
            if distance <= 6 and texture_similarity(image_path,previous['path'])>=.85:
                audit['excluded'] = True
                audit['new_near_duplicate'] = previous['path']
        audits.append(audit)
        if audit['excluded']:
            excluded.append(item['stem'])
            continue
        new_prints.append((fp, item['role']))
        with Image.open(image_path) as im:
            size = im.size
        masks = {}
        label_info = {}
        for code, remote in item['annotations_remote'].items():
            path = ROOT / 'data' / remote
            with Image.open(path) as im:
                assert im.size == size, (image_path, code, im.size, size)
                a = np.asarray(im.convert('L'))
            assert set(np.unique(a)).issubset({0, 1, 255}), (code, np.unique(a))
            masks[code] = str(path)
            label_info[code] = dict(pixels=int((a > 0).sum()), sha256=sha(path))
        keep.append(dict(image_id='DDR_' + item['stem'], role=item['role'], source_dataset='DDR', label=None,
                         image_path=str(image_path), sha256=fp['sha256'], annotations=masks,
                         annotation_info=label_info, source_split=item['source_split'], filename_group=item['filename_group'],
                         original_size=list(size), prepared_root=str(ROOT / 'prepared_v6'),
                         preparation_manifest=str(ROOT / 'manifest.json')))
    assert {r['filename_group'] for r in keep if r['role']=='lesion_dev'}.isdisjoint(
        {r['filename_group'] for r in keep if r['role']=='lesion_confirm'})
    counts = {role: sum(r['role']==role for r in keep) for role in ('lesion_dev', 'lesion_confirm')}
    assert min(counts.values()) >= 20
    protocol = dict(version='region_fusion_DDR_pilot_20261213', counts=counts,
        basic_manifest_sha256=sha(PROJECT / 'basic_v6/frozen_manifest.json'),
        round1_receipt_sha256=sha(PROJECT / 'lesion_extension/round1_receipt.json'),
        source_revision=plan['revision'],
        selection='Highest whole-FOV per-image macro Dice on lesion_dev only. Ties favor fewer added pixels; baseline eligible.',
        frozen_models=['source_pca96', 'he fixed .775', 'paper4 fixed normal-calibration threshold'],
        image_level_fusion_unchanged=True, no_new_model_weight_training=True,
        official_test_untouched=True, historical_27_not_for_selection=True,
        prediction_before_truth=True,
        rules=['pca', 'he', 'paper4', 'baseline', 'union', 'supported', 'bright3', 'bright6', 'bright3_supported', 'consensus', 'consensus_bright3'],
        rule_definitions=dict(baseline='PCA96 native OR fixed HE .775', union='baseline OR full paper4 native',
          supported='baseline OR paper4 components touching a 3-pixel dilation of PCA native',
          bright3='baseline OR paper4 components area >=3 and median(green - Gaussian(green,sigma6)) >=3',
          bright6='same as bright3, median >=6', bright3_supported='bright3 and supported for added paper4 components',
          consensus='HE OR mutually supported whole PCA/paper4 components (3-pixel proximity). Preserve PCA components touching outside paper4 analysis ROI.',
          consensus_bright3='consensus, but new paper4 components also require bright3'),
        selection_candidates=['baseline', 'union', 'supported', 'bright3', 'bright6', 'bright3_supported', 'consensus', 'consensus_bright3'],
        lesion_types=['MA','HE','EX','SE'],
        empty_truth_policy='Empty-empty Dice=1, otherwise standard Dice; also report positive-only macro Dice.',
        duplicate_screen=dict(reference_photos=len(refs), prior_exact_sha=True, cropped_pHash63_both_horizontal_orientations=True,
                              candidate_hamming_max=6, exclusion_requires_vascular_texture_correlation_at_least=.85, excluded=excluded,
                              limitation='Approximate content screen; no patient IDs and no proven complete independence'),
        rows=keep)
    dump(ROOT / 'content_audit.json', dict(reference_photos=len(refs), audited=audits, excluded=excluded))
    # Separate immutable preparation manifest from the protocol so later reporting
    # never invalidates the prepared cache provenance.
    dump(ROOT / 'manifest.json', dict(version=protocol['version'], rows=keep))
    dump(ROOT / 'protocol.json', protocol)
    print('PROTOCOL', counts, 'excluded', excluded, 'reference_photos', len(refs), flush=True)


if __name__ == '__main__':
    main()
