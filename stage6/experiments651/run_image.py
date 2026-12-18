"""Run locally from a frozen intermediate result (original masks remain unchanged)."""
import argparse,sys,subprocess
from pathlib import Path
import os
from policy import network as load_od,apply,ARMS,ROOT,D
import numpy as np,torch,cv2,json,hashlib
from PIL import Image
sys.path.insert(0,str(D.parent/'experiments65'))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--upstream',type=Path,help='Optional existing intermediate output including base56')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS,default='BCD')
    args=p.parse_args()
    img=args.image.resolve(strict=True)
    out=args.output.resolve()
    if not __debug__:raise RuntimeError('Keep Python assertions enabled')
    if out.exists() and any(out.iterdir()):raise FileExistsError('Select an empty output folder')
    if img.is_dir():
        if args.upstream:p.error('--upstream accepts only one photograph')
        photos=sorted(f for f in img.iterdir() if f.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'} and f.is_file())
        if not photos or len({x.stem.casefold() for x in photos})!=len(photos):p.error('Require photos with distinct stems')
        for f in photos:
            subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--image',str(f),'--output',str(out/f.stem),'--arm',args.arm],check=True)
        return
    up=args.upstream.resolve(strict=True) if args.upstream else out/'intermediate'
    os.chdir(ROOT)
    if args.upstream is None:
        subprocess.run([sys.executable,'-B','-X','utf8',str(D.parent/'experiments65/run_image.py'),'--image',str(img),'--output',str(up)],check=True)
    from core65 import OUT,features
    from inputs63 import read_rgb,canvas
    from predict64 import network,pred
    from infer63 import setup
    def read(q):return json.loads((up/q).read_text('utf-8-sig'))
    def mask(q):return np.array(Image.open(up/q).convert('L'))>0
    info=read('result.json');previous=read('base56/summary.json')
    assert info['source']==previous['source']==hashlib.sha256(img.read_bytes()).hexdigest()
    joint=mask('stage65_joint.png');old=mask('base56/stable_native.png')
    assert joint.sum()==info['joint'] and not np.any(old&~joint)
    setup()
    rgb=read_rgb(img)
    _,valid,(l,t,w,h)=features(rgb)
    pix=torch.from_numpy(canvas(rgb,np.load(OUT/'normal_pca.npz')['matrix'])).cuda()[None]
    fold=info['fold']
    heat=torch.stack([pred(network(i),pix) for i in ([fold] if fold else range(1,6))]).mean(0)
    heat=(heat*255).round().byte().cpu().numpy()[0,t:t+h,l:l+w]
    heat[~valid.astype(bool)]=0
    raw=cv2.imdecode(np.fromfile(img,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1].copy()
    assert raw.shape[:2]==joint.shape
    refined=apply(load_od(),raw,previous['centers'],heat,old,joint,args.arm)
    out.mkdir(exist_ok=True,parents=True)
    Image.fromarray(np.uint8(refined)*255).save(out/('stage651_'+args.arm+'.png'))
    stats=dict(version='正式版',source=info['source'],arm=args.arm,fold=fold,base=int(joint.sum()),kept=int(refined.sum()),removed=int(joint.sum()-refined.sum()))
    (out/'result.json').write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=='__main__':main()
