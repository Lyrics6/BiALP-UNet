"""Select representative changes from the aligned evaluation grid."""
from score45 import *
def plot45():
    fx.prior.init()
    rows=get(R45/'per_photo.json')
    cfg=get(R45/'selection.json')
    key=cfg['primary']
    lookup={r['image_id']:r for r in ordered45()}
    out=[]
    d=D45/'gallery'
    d.mkdir(exist_ok=True)
    for i,(role,sign) in enumerate([('fresh',1),('lesion_confirm',-1),('round_holdout',1),('round_holdout',-1)]):
        metric='field_fpr' if role=='round_holdout' else 'dice'
        def change(r):
            v=r['stats']
            return (v[key][metric]-v['standard'][metric])*(-1 if role=='round_holdout' else 1)
        row=max((r for r in rows if r['role']==role),key=lambda r:sign*change(r))
        rid=row['id']
        r=lookup[rid]
        a,y,labels,refs,s=read45(r)
        f=a['fov']
        def full(v):
            t=np.zeros_like(f)
            t[f]=v
            return t
        orig=full(refs['standard'])
        final=full(s[KEYS45.index(key)]>cfg['cuts'][key])
        truth=full(y)
        delta=(orig!=final)&((final==truth) if sign==1 else (final!=truth))
        if not delta.any():delta=orig|final|truth
        center=cv2.blur(delta.astype('f'),(79,79))
        cy,cx=np.unravel_index(center.argmax(),f.shape)
        cy=int(np.clip(cy,80,f.shape[0]-80))
        cx=int(np.clip(cx,80,f.shape[1]-80))
        with Image.open(r['image_path']) as im:
            img=np.asarray(im.convert('RGB').transform((f.shape[1],f.shape[0]),Image.Transform.AFFINE,tuple(np.linalg.inv(a['matrix'])[:2].ravel()),resample=Image.Resampling.BILINEAR))
        for j,(mask,color) in enumerate([(np.zeros_like(f),[0,0,0]),(truth,[255,220,0]),(orig,[18,243,229]),(final,[18,243,229])]):
            rgb=img.copy()
            rgb[mask]=.28*rgb[mask]+.72*np.array(color)
            Image.fromarray(rgb[cy-80:cy+80,cx-80:cx+80]).resize((320,320),Image.Resampling.NEAREST).save(d/f'{i}_{j}.png')
        out.append(dict(id=rid,role=role,metric=metric,old=row['stats']['standard'][metric],new=row['stats'][key][metric],xy=[cx,cy]))
    save(R45/'gallery.json',out)
    print(out)
if __name__=='__main__':plot45()
