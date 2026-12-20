"""BiALP-UNet 联合版 entry point. Each result folder contains lesions.png."""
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
    if not __debug__:
        cli.error('Keep assertions enabled')
    sys.path.insert(0, str(pipeline.parents[1] / 'joint'))
    from detect import init_weights, finish
    init_weights()
    subprocess.run([sys.executable, '-B', '-X', 'utf8', str(pipeline),
                    '--image', str(photo), '--output', str(dest)], check=True)
    if photo.is_dir():
        for item in sorted(photo.iterdir()):
            if item.is_file() and item.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}:
                finish(item, dest / item.stem)
    else:
        finish(photo, dest)


if __name__ == '__main__':
    main()
