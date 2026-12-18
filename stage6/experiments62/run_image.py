"""Run frozen 5.6, then add the two exploratory six-branch candidates."""
from pathlib import Path
import sys,os,argparse
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    img=args.image.resolve(strict=True)
    dest=args.output.resolve()
    if dest.exists() and any(dest.iterdir()):raise FileExistsError('Use a new output directory')
    home=Path(__file__).resolve().parent
    root=home.parents[1]
    os.chdir(root)
    sys.path.insert(0,str(root/'stage5/stable56'))
    import run_image as frozen
    import torch,cv2,numpy as np
    from PIL import Image
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    assert torch.cuda.is_available()
    dest.mkdir(parents=True,exist_ok=True)
    original=frozen.raw_fov45
    def record(a,shape):
        f=original(a,shape)
        Image.fromarray(f).save(dest/'field.png')
        return f
    frozen.raw_fov45=record
    try:frozen.run(img,dest/'base56','cuda')
    finally:frozen.raw_fov45=original
    # A fresh interpreter avoids collisions between old training scripts.
    import subprocess
    subprocess.run([sys.executable,'-B','-X','utf8',str(home/'add_masks.py'),str(img),str(dest)],check=True)
if __name__=='__main__':main()
