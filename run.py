"""Official RetinaPCA-UNet entry point. Each result folder contains lesions.png."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--image', type=Path, required=True, help='One photo or a folder of photos')
    cli.add_argument('--output', type=Path, required=True, help='Empty destination')
    args = cli.parse_args()
    photo = args.image.resolve(strict=True)
    dest = args.output.resolve()
    pipeline = Path(__file__).resolve().parent / 'stage6/experiments651/run_image.py'
    subprocess.run([sys.executable, '-B', '-X', 'utf8', str(pipeline),
                    '--image', str(photo), '--output', str(dest)], check=True)
    results = list(dest.glob('*/stage651_BCD.png')) if photo.is_dir() else [dest / 'stage651_BCD.png']
    if not results:
        raise RuntimeError('Inference produced no masks')
    for result in results:
        target = result.with_name('lesions.png')
        if target.exists():
            raise FileExistsError(target)
        result.rename(target)
        print(target)


if __name__ == '__main__':
    main()
