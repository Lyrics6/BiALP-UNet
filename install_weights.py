"""Install the frozen assets into this checkout and verify SHA-256 using only stdlib."""
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import argparse
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
JOINT_SHA = '06728e685bc02ffca718e14bb6cf0db0b9c86520309fe84a6a6f1f8469e196b7'
SHA = '04646ac57aef22654dbac53d7a7e25440b9024f8f42af073dee1fdc133028ba8'

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path, nargs='?', help='Omit to verify installed files')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'weights.json').read_text('utf-8'))
    joint = json.loads((ROOT / 'stage6/joint/weights.json').read_text('utf-8'))
    if not args.archive:
        manifest.update(joint)
    elif (checksum := digest(args.archive)) == JOINT_SHA:
        manifest = joint
    elif checksum != SHA:
        raise ValueError('Unexpected weight archive SHA-256')
    disc = ROOT / 'stage6/experiments651/disc.pt'
    if not disc.is_file() or digest(disc) != 'b53d14b43538877dee053c5936abf73a975d48e6b25e384ee81a7d600bf65e76':
        raise ValueError('Missing or altered disc.pt in the checkout')
    needed = {}
    for k, expected in manifest.items():
        dst = (ROOT / k).resolve()
        if not dst.is_relative_to(ROOT) or dst.suffix not in {'.pt', '.npz', '.joblib'}:
            raise ValueError(k)
        if not dst.exists():
            needed[k] = dst
        elif digest(dst) != expected:
            raise ValueError(f'Existing file differs, refusing to overwrite {k}')
    if needed and not args.archive:
        raise FileNotFoundError(f'Missing {len(needed)} assets. Supply the release ZIP.')
    if needed:
        with ZipFile(args.archive) as archive:
            if set(archive.namelist()) != set(manifest):
                raise ValueError('Unexpected archive contents')
            for k, dst in needed.items():
                dst.parent.mkdir(exist_ok=True, parents=True)
                temp = NamedTemporaryFile(dir=dst.parent, delete=False)
                tmp = Path(temp.name)
                try:
                    with temp, archive.open(k) as src:
                        while chunk := src.read(1024*1024):
                            temp.write(chunk)
                    if digest(tmp) != manifest[k]:
                        raise ValueError(k)
                    tmp.rename(dst)
                finally:
                    tmp.unlink(missing_ok=True)
    print(f'Installed {len(needed)}, verified {len(manifest)} assets + disc.pt')

if __name__ == '__main__':
    main()
