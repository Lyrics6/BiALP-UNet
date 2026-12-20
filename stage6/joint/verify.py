"""Verify the published masks, classroom measurements and optional local reruns. No GPU needed."""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
from statistics import mean
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TEACHER = HERE.parents[1] / 'teacher65/展示结果/逐图'


def rows(name):
    with (HERE / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def mask(p):
    with Image.open(p) as im:
        return np.asarray(im.convert('L')) > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, help='Optional run.py output folder for a batch of the original photos')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Enable assertions')
    photos = rows('photos.csv')
    assert len(photos) == len({p['id'] for p in photos}) == 227
    classroom = []
    diffs = []
    for p in photos:
        file = HERE / p['mask']
        assert sha256(file.read_bytes()).hexdigest() == p['sha256'], file
        key = p['id']
        if key.startswith('IDRiD_'):
            expected = mask(file)
            case = TEACHER / key
            assert np.array_equal(mask(case / 'lesions.png'), expected), key
            gt = mask(case / 'annotation.png')
            tp = int((expected & gt).sum())
            assert tp == int(p['tp']) and int(expected.sum()) - tp == int(p['fp']), key
            assert int(gt.sum()) == int(p['gt']), key
            dice = 2 * tp / (gt.sum() + expected.sum())
            assert abs(dice - float(p['dice'])) < 1e-9, key
            classroom.append(dice)
        if args.batch:
            result = args.batch / key / 'lesions.png'
            if result.exists():
                diffs.append((key, int(np.count_nonzero(mask(result) != mask(file)))))
    assert len(classroom) == 15
    for row in rows('summary.csv'):
        if row['group'] == 'IDRiD':
            assert abs(mean(classroom) - float(row['dice'])) < 1e-9
    print(f'227 archive hashes verified. Classroom 15 mean Dice {mean(classroom):.6f}.')
    if args.batch:
        if not diffs:
            parser.error('No matching image names')
        print('Differences in pixels', diffs)


if __name__ == '__main__':
    main()
