"""Examples selected after scoring, with identical zoom and colors across variants."""
from metrics41 import *
def make():
    fx.prior.init()
    rows=[r for r in get(RESULT/'per_photo.json') if r['role']=='fresh']
    ref={r['image_id']:r for r in fx.old.cohorts()}
    cuts=get(RESULT/'selection.json')['cut']
    methods=['1536F','1920F']
    examples=[]
    for k in methods:
        vals=sorted(rows,key=lambda r:r['stats'][k]['dice']-r['stats']['960F']['dice'])
        for title,r in [('改善最多',vals[-1]),('下降最多',vals[0])]:
            rid=r['id']
            src=ref[rid]
            a,s,_=read(src,KEYS)
            y,m=fx.prior.truth(src,a)
            f=a['fov']
            def full(t):
                z=np.zeros_like(f,bool);z[f]=t
                return z
            truth=full(y)
            base=full(s['960F']>cuts['960F'])
            focus=full(s[k]>cuts[k])
            changed=(base!=focus)&((focus==truth) if title=='改善最多' else (base==truth))
            if not changed.any():changed=truth
            yy,xx=np.where(f)
            crop=np.s_[yy.min():yy.max()+1,xx.min():xx.max()+1]
            heat=cv2.boxFilter(changed.astype('f'),-1,(80,80),normalize=False,borderType=cv2.BORDER_CONSTANT)
            cy,cx=np.unravel_index(heat.argmax(),heat.shape)
            top=int(np.clip(cy-64,0,f.shape[0]-128));left=int(np.clip(cx-64,0,f.shape[1]-128))
            detail=np.s_[top:top+128,left:left+128]
            with Image.open(src['image_path']) as im:
                rgb=np.array(im.convert('RGB').transform((f.shape[1],f.shape[0]),Image.Transform.AFFINE,
                  tuple(np.linalg.inv(a['matrix'])[:2].ravel()),resample=Image.Resampling.BILINEAR))
            rgb[~f]=0
            folder=HERE/'gallery'/f'{k}_{rid}'
            folder.mkdir(parents=True,exist_ok=True)
            Image.fromarray(rgb[detail]).save(folder/'input.png')
            fullimg=rgb.copy()
            cv2.rectangle(fullimg,(left,top),(left+127,top+127),(0,240,240),2)
            Image.fromarray(fullimg[crop]).save(folder/'location.png')
            for key,score in s.items():
                pred=full(score>cuts[key])
                assert int((pred&truth).sum())==r['stats'][key]['tp']
                pic=np.uint8(rgb*.52)
                pic[truth]=[26,238,196];pic[pred]=[255,112,40];pic[pred&truth]=255
                Image.fromarray(pic[detail]).save(folder/(key+'.png'))
                Image.fromarray(pic[crop]).save(folder/(key+'_full.png'))
            examples.append(dict(id=rid,folder=folder.name,label=k+' '+title,dice={m:v['dice'] for m,v in r['stats'].items()}))
    save(HERE/'gallery/index.json',examples)
if __name__=='__main__':make()
