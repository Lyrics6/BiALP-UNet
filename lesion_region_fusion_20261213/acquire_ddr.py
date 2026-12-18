"""Acquire a fixed, label-blind DDR subset from an open public mirror.

Original DDR terms: CC BY-NC-SA 4.0, non-commercial coursework.
Images/masks remain in this workspace; the report records all provenance.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import urlopen
from urllib.parse import quote
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parent
REPO = 'ctmedtech/DDR-dataset'
API = 'https://huggingface.co/api/datasets/' + REPO


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')


def get(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / 'download_plan.json'
    if lock.exists():
        plan = json.loads(lock.read_text(encoding='utf8'))
    else:
        info = json.loads(get(API))
        rev = info['sha']
        listings, files, rows = {}, {}, []
        used_groups = set()
        # This is a small pilot: leave the official test split untouched.
        for split, count, role in [('train', 80, 'lesion_dev'), ('val', 40, 'lesion_confirm')]:
            paths = ['lesion_segmentation/images/' + split] + [
                f'lesion_segmentation/annotations/{split}/{c}' for c in ('MA', 'HE', 'EX', 'SE')]
            for path in paths:
                entries = json.loads(get(API + '/tree/' + rev + '/' + path + '?limit=1000'))
                assert len(entries) < 1000
                listings[path] = entries
                files.update({e['path']: e for e in entries if e['type'] == 'file'})
            candidates = sorted(listings[paths[0]], key=lambda e: hashlib.sha256(
                ('20261213|' + e['path']).encode()).hexdigest())
            selected = []
            for entry in candidates:
                stem = Path(entry['path']).stem
                # Conservatively keep filename siblings in one subset. This is
                # not a verified patient identifier, which DDR does not expose here.
                group = stem.rsplit('-', 1)[0] if '-' in stem else stem
                if group in used_groups:
                    continue
                annotations = {c: f'lesion_segmentation/annotations/{split}/{c}/{stem}.tif'
                               for c in ('MA', 'HE', 'EX', 'SE')}
                if not all(p in files for p in annotations.values()):
                    continue
                used_groups.add(group)
                selected.append(dict(stem=stem, filename_group=group, source_split=split,
                                     role=role, image_remote=entry['path'], annotations_remote=annotations))
                if len(selected) == count:
                    break
            assert len(selected) == count
            rows += selected
        selected_files = sorted({p for r in rows for p in [r['image_remote'], *r['annotations_remote'].values()]})
        plan = dict(repo=REPO, revision=rev, selected_before_loading_labels=True,
                    seed='sha256(20261213|remote_path)', counts=dict(dev=80, confirm=40),
                    official_test_untouched=True, rows=rows,
                    files=[files[p] for p in selected_files],
                    source='https://github.com/nkicsl/DDR-dataset',
                    license='CC BY-NC-SA 4.0; cite Li et al., Information Sciences 501 (2019), 511-522',
                    limitation='Public mirror, not an original-author checksum; patient identifiers unavailable')
        dump(lock, plan)
        dump(ROOT / 'remote_listings.json', listings)
        (ROOT / 'DDR_original_README.md').write_bytes(get('https://raw.githubusercontent.com/nkicsl/DDR-dataset/master/README.md'))
        (ROOT / 'DDR_mirror_README.md').write_bytes(get('https://huggingface.co/datasets/' + REPO + '/raw/' + rev + '/README.md'))
    def download(entry):
        target = ROOT / 'data' / entry['path']
        expected = entry.get('lfs', {}).get('oid')
        if target.exists() and target.stat().st_size == entry['size']:
            sha = digest(target)
            if not expected or sha == expected:
                return dict(path=entry['path'], bytes=entry['size'], sha256=sha, retained=True)
        content = get('https://huggingface.co/datasets/' + REPO + '/resolve/' + plan['revision'] + '/' + quote(entry['path']))
        assert len(content) == entry['size'], entry['path']
        sha = hashlib.sha256(content).hexdigest()
        if expected:
            assert sha == expected
        else:
            assert hashlib.sha1(('blob ' + str(len(content)) + '\0').encode() + content).hexdigest() == entry['oid']
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + '.partial')
        temporary.write_bytes(content)
        temporary.replace(target)
        return dict(path=entry['path'], bytes=len(content), sha256=sha, retained=False)
    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download, entry) for entry in plan['files']]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results) % 40 == 0 or len(results) == len(futures):
                print('DOWNLOAD', len(results), '/', len(futures), flush=True)
    dump(ROOT / 'download_receipt.json', dict(revision=plan['revision'], files=sorted(results, key=lambda r: r['path']),
                                            files_verified=True, bytes=sum(r['bytes'] for r in results)))
    print('DOWNLOAD_COMPLETE', len(results), flush=True)


if __name__ == '__main__':
    main()
