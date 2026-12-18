"""Official base entry for raw photographs. Default: accept every valid fusion proposal."""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pipeline import HOME,BASE,MODES,VERSION,Upstream as Engine,sha,get,save,np,Image,write_stage,preprocess
MANIFEST=HOME/'runtime_manifest.json'

def verify_assets(pca=False):
    stamp=get(MANIFEST)
    if stamp['default']!='full' or stamp['version']!=VERSION:raise ValueError('Unexpected release')
    for section in (['basic','pca'] if pca else ['basic']):
        for path,expected in stamp[section].items():
            if sha(BASE/path)!=expected:raise ValueError('Changed dependency: '+path)
    return stamp

class Upstream(Engine):
    def __init__(self,device=None,mode='full'):
        if mode not in MODES:raise ValueError(mode)
        self.manifest=verify_assets()
        self.manifest_sha256=sha(MANIFEST)
        super().__init__(device,mode)
    def run(self,path):
        data=super().run(path)
        data.update(basic_manifest_sha256=self.manifest_sha256,device=self.net.device.type,
                    proposal_applied=self.mode=='full' and data['center_decision']['status']!='retain'
                    or self.mode in ('automatic','selective') and data['center_decision']['status']=='automatic')
        return data

def image_out(path,x):
    Image.fromarray(x.astype('uint8')*255 if x.dtype==bool else x).save(path)

def analyze(data,dest,recalibrate=False):
    from stages import AlignedBackground,pack,threadpool_limits
    from calibration import settings,score_maps
    from calibrate import full
    if data['center_mode']!='full':raise ValueError('Use full mode or the original historical PCA program')
    verify_assets(pca=True)
    with threadpool_limits(limits=1):
        out=AlignedBackground().predict(data,data['center_decision'])
        values,thresholds=score_maps(pack(data,out),settings(recalibrate))
    f=data['fov']
    ratio=full(values['both']/thresholds['both'],f)
    pred=full(values['both']>thresholds['both'],f)
    dest.mkdir(exist_ok=True,parents=True)
    image_out(dest/'stage1.png',out['check']['rgb'])
    image_out(dest/'background.png',out['final'])
    image_out(dest/'candidate.png',pred)
    image_out(dest/'valid.png',out['valid_new'])
    np.savez_compressed(dest/'scores.npz',fov=f,matrix=data['matrix'],ratio=ratio,weights=out['check']['weights'],
                        **{k:full(v,f) for k,v in values.items()})
    save(dest/'summary.json',dict(branch='both',thresholds=thresholds,calibration='recalibrated' if recalibrate else 'frozen',
        coverage=float(out['valid_new'][f].mean()),candidate_fraction=float(pred[f].mean()),
        quality=out['check']['diagnostics']))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--image',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True,help='New or empty directory for this photograph')
    cli.add_argument('--mode',choices=MODES,default='full')
    cli.add_argument('--device',choices=['cuda','cpu'])
    cli.add_argument('--pca',action='store_true')
    cli.add_argument('--recalibrate',action='store_true',help='Use the saved alternative calibration')
    args=cli.parse_args()
    if args.recalibrate and not args.pca:cli.error('--recalibrate needs --pca')
    if args.pca and args.mode!='full':cli.error('--pca uses full alignment only')
    folder=args.output
    if folder.exists() and any(folder.iterdir()):cli.error('Choose a new or empty output folder')
    engine=Upstream(args.device,args.mode)
    data=engine.run(args.image)
    write_stage(folder,data,sha(args.image),dict(release=engine.manifest_sha256,mode=args.mode))
    save(folder/'centers.json',dict(od=data['centers'][0].tolist(),fovea=data['centers'][1].tolist(),
        mode=args.mode,applied=data['proposal_applied'],review=data['center_review_reasons'],matrix=data['matrix'].tolist()))
    with Image.open(args.image) as f:
        preprocess.warp(f.convert('RGB'),data['matrix'],engine.renderer.size).save(folder/'aligned.png')
    for k in ('fov','normalized','filled','repair_mask','vessel_mask','hemorrhage_protection_mask'):
        image_out(folder/(k+'.png'),data[k])
    if args.pca:analyze(data,folder/'pca',args.recalibrate)
    print('Saved',folder,args.mode,data['centers'].tolist(),'proposal applied',data['proposal_applied'])
if __name__=='__main__':main()
