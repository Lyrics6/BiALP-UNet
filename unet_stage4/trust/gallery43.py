"""Display matched crops for successes and failures under the locked threshold."""
from measure43 import *
def run():
    fx.prior.init()
    ref={r['image_id']:r for r in fx.old.cohorts()}
    rows=get(RESULT/'per_photo.json')
    s=[r for r in rows if r['role']=='fresh']
    rank=sorted(s,key=lambda r:r['fixed']['ABC']['dice']-r['fixed']['base']['dice'])
    normals=[r for r in rows if r['role']=='round_holdout']
    vessel=max(normals,key=lambda r:r['fixed']['feedback']['vessel_fpr']-r['fixed']['ABC']['vessel_fpr'])
    worse=max(normals,key=lambda r:r['fixed']['ABC']['field_fpr']-r['fixed']['base']['field_fpr'])
    gallery=[]
    for idx,(r,title) in enumerate([(rank[-1],'三项合用相对首次检测改善最多'),(rank[0],'三项合用相对首次检测下降最多'),(vessel,'三项合用相对反馈版减少血管误报最多'),(worse,'三项合用相对首次检测误报增量最大')]):
        rid=r['id']
        src=ref[rid]
        vals,y,_,zones=read(src,True)
        d=T/'gallery'/str(idx)
        d.mkdir(exist_ok=True,parents=True)
        with np.load(H/'inference'/rid/'reference.npz') as z:
            f=z['fov']
            affine=tuple(np.linalg.inv(z['matrix'])[:2].ravel())
        def full(v):
            t=np.zeros_like(f,dtype=v.dtype);t[f]=v
            return t
        pred={k:full(vals[k]>.70) for k in METHODS}
        truth=full(y)
        baseline=pred['feedback'] if idx==2 else pred['base']
        changes=(pred['ABC']!=baseline)&((pred['ABC']==truth) if idx in (0,2) else (baseline==truth))
        if idx==2:changes&=full(zones['vessel'])
        if not changes.any():changes=truth|baseline|pred['ABC']
        h=cv2.boxFilter(changes.astype('f'),-1,(86,86),normalize=False,borderType=cv2.BORDER_CONSTANT)
        cy,cx=np.unravel_index(h.argmax(),h.shape)
        top=int(np.clip(cy-64,0,f.shape[0]-128))
        left=int(np.clip(cx-64,0,f.shape[1]-128))
        box=np.s_[top:top+128,left:left+128]
        with Image.open(src['image_path']) as im:
            original=np.array(im.convert('RGB').transform((f.shape[1],f.shape[0]),Image.Transform.AFFINE,affine,resample=Image.Resampling.BILINEAR))
        original[~f]=0
        def store(k,image):
            Image.fromarray(image[box]).save(d/(k+'.png'))
            Image.fromarray(image).save(d/(k+'_full.png'))
        store('input',original)
        for k,mask in pred.items():
            assert r['fixed'][k]['tp']==int((truth&mask).sum()) and r['fixed'][k]['fp']==int((mask&~truth).sum())
            image=np.uint8(original*.55)
            image[truth]=[24,232,207]
            image[mask]=[255,116,43]
            image[truth&mask]=255
            store(k,image)
        for k in ['vessel_factor','agreement_factor','trust_raw','trust_first','trust_second','effective_second']:
            field=full(vals[k])
            heat=cv2.applyColorMap(np.uint8(np.clip(field*255,0,255)),cv2.COLORMAP_INFERNO)[:,:,::-1]
            heat[~f]=0
            store(k,heat)
        gallery.append(dict(id=rid,title=title,folder=idx,stats=r['fixed']))
    save(T/'gallery/index.json',gallery)
if __name__=='__main__':run()
