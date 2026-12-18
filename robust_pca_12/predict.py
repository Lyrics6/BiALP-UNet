"""Image-only entry. Both stages are optional side outputs, never modify the frozen upstream."""
from calibrate import *
import argparse
from PIL import Image
def render(out,stem,pixels,box):
    img=Image.fromarray(pixels)
    img.crop(box).save(out/(stem+'.png'))
def apply(a,v,out):
    q,noise=load_calibration()
    model=Background()
    z=model.predict(a,v)
    f=a['fov']
    val=full(z['valid_new'][f],f)
    raw=dict(fov=f,**{k:b[f] for k,b in z['raw'].items()})
    scaled=scores(raw,noise)
    scores_full={k:full(b/q[k],f) for k,b in scaled.items()}
    init=scores_full['pilot']
    final=scores_full['both']
    c=z['check']
    import conservative
    config=get(ROOT/'conservative.json')
    assert config['code']==sha(ROOT/'conservative.py') and config['calibration']==sha(ROOT/'calibration.json')
    conservative_scores,scale=conservative.combined({k:x[f] for k,x in scores_full.items()},f,config['normal'])
    safe=full(conservative_scores,f)
    # Disagreement within the optic disc neighbourhood is reported even if neither final mask fires.
    near_review=(OD<=36)&((init>1)|(scores_full['quality']>1)|(final>1))&(safe<=1)
    # Keep the original evidence for review wherever a candidate is lost near the disc or suspect fill.
    disagreement=(init>1)&(final<=1)&((OD<=48)|(c['repair_doubt']>.3)|(c['geometry_risk']>.45))
    assert not (disagreement&~f).any() and not ((final>1)&~val).any()
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'analysis.npz',matrix=a['matrix'],centers=a['centers'],fov=f,
        valid=val,weights=c['weights'],repair_doubt=c['repair_doubt'],restored=c['restored'],
        adjusted=c['rgb'],geometry_risk=c['geometry_risk'],background=z['final'],
        score=final,mask=final>1,review=disagreement,conservative_ratio=safe,conservative_mask=safe>1,
        disc_review=near_review,**{k+'_ratio':m for k,m in scores_full.items()})
    scores_full['conservative']=safe
    y,x=np.nonzero(f)
    box=(int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1))
    render(out,'input',a['filled'],box)
    render(out,'adjusted',c['rgb'],box)
    render(out,'background',z['final'],box)
    for name,field in [('pilot',init/2),('both',final/2),('risk',1-c['weights']),('conservative',safe/2)]:
        cmap=cv2.applyColorMap(np.clip(field*255,0,255).astype('uint8'),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
        cmap[~f]=0
        render(out,name,cmap,box)
    for name,mask in [('candidate',final>1),('review',disagreement),('conservative_mask',safe>1),('disc_review',near_review)]:
        Image.fromarray(mask.astype('uint8')*255).save(out/(name+'.png'))
    stats={}
    for label,region in [('disc',OD<=36),('field',f),('fovea',FV<=50)]:
        m=f&region
        stats[label]={k:dict(hits=int((b[m]>1).sum()),mean_ratio=float(b[m].mean()) if m.any() else None) for k,b in scores_full.items()}
    meta=dict(diagnostics=c['diagnostics'],review_pixels=int(disagreement.sum()),stats=stats,conservative_scale=scale,
        disc_review_pixels=int(near_review.sum()),
        coverage=float(val[f].mean()),thresholds=q,display_crop_xyxy=box,score_rule='ratio to calibrated cutoff, positive if > 1, no lesion probability',
        analysis_sha256=sha(out/'analysis.npz'),calibration_sha256=sha(ROOT/'calibration.json'))
    return meta
def main():
    from views import infer,SubmissionCenterDetector
    from upstream_adapter import Upstream
    parser=argparse.ArgumentParser()
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'new')
    parser.add_argument('--device',choices=['cuda','cpu'],default=None)
    args=parser.parse_args()
    design()
    source=args.image.resolve()
    digest=sha(source)
    folder=args.output.resolve()/digest[:16]
    if (folder/'summary.json').exists():raise FileExistsError('Use a fresh output directory for another run')
    eng=Upstream(device='cpu')
    a=eng.run(source)
    with Image.open(source) as im:rgb=np.asarray(im.convert('RGB')).copy()
    detector=SubmissionCenterDetector(device=args.device)
    v=infer(detector,rgb)
    with threadpool_limits(limits=1):
        meta=apply(a,v,folder)
    meta.update(source_sha256=digest,device=detector.device.type,view_data=v,entry_sha256=sha(Path(__file__)))
    save(folder/'summary.json',meta)
    print(folder,meta['diagnostics']['warnings'],meta['stats']['disc'],flush=True)
if __name__=='__main__':main()
