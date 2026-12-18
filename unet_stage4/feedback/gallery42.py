"""Show the same local field before and after reconstruction and prediction."""
from scoring42 import *
def main():
    fx.prior.init()
    tests={r['image_id']:r for r in fx.old.cohorts()}
    scores=get(P/'per_photo.json')
    grp=[r for r in scores if r['role']=='fresh']
    selected=[]
    for key in ['both','trained']:
        delta=lambda r:r['fixed'][key]['dice']-r['fixed']['base']['dice']
        ordered=sorted(grp,key=delta)
        label='原网络读入反馈背景' if key=='both' else '重训后'
        selected.extend([(key,label+'改善最多',ordered[-1]),(key,label+'下降最多',ordered[0])])
    normals=[r for r in scores if r['role']=='round_holdout']
    selected.append(('both','正常图上双路反馈增加误报面积最多',max(normals,key=lambda r:r['fixed']['both']['field_fpr']-r['fixed']['base']['field_fpr'])))
    out=[]
    for i,(key,title,row) in enumerate(selected):
        rid=row['id']
        r=tests[rid]
        folder=HERE/'gallery'/str(i)
        folder.mkdir(exist_ok=True,parents=True)
        a,s,meta=predictions(r,True)
        f=a['fov']
        y,_=fx.prior.truth(r,a)
        d=HERE/'context'/rid
        shape=f.shape
        def full(v):
            t=np.zeros(shape+v.shape[1:],v.dtype);t[f]=v
            return t
        truth=full(y)
        base=full(s['base']>.7);end=full(s[key]>.7)
        mask=(end!=base)&((end==truth) if '改善' in title else (base==truth))
        if not mask.any():mask=base|truth
        heat=cv2.boxFilter(mask.astype('f'),-1,(72,72),normalize=False,borderType=cv2.BORDER_CONSTANT)
        cy,cx=np.unravel_index(heat.argmax(),shape)
        top=int(np.clip(cy-64,0,shape[0]-128));left=int(np.clip(cx-64,0,shape[1]-128))
        box=np.s_[top:top+128,left:left+128]
        with Image.open(r['image_path']) as im:
            original=np.array(im.convert('RGB').transform((shape[1],shape[0]),Image.Transform.AFFINE,
              tuple(np.linalg.inv(a['matrix'])[:2].ravel()),resample=Image.Resampling.BILINEAR))
        original[~f]=0
        def write(k,pic):
            Image.fromarray(pic[box]).save(folder/(k+'.png'))
            Image.fromarray(pic).save(folder/(k+'_full.png'))
        write('input',original)
        for k in ['base','both']:write(k+'_bg',full(np.load(d/(k+'_rgb.npy'))))
        inp,_,_=fetch(r)
        drop=1-multiplier(inp,s['base'])
        viz=cv2.applyColorMap(np.uint8(drop*255),cv2.COLORMAP_INFERNO)[:,:,::-1]
        viz[~f]=0
        write('map',viz)
        for k in ALL:
            pred=full(s[k]>.70)
            z=row['fixed'][k]
            assert int((pred&truth).sum())==z['tp'] and int((pred&~truth).sum())==z['fp']
            img=np.uint8(original*.55)
            img[truth]=[29,234,204];img[pred]=[255,125,50];img[pred&truth]=255
            write(k,img)
        out.append(dict(id=rid,title=title,stats=row['fixed'],n=i))
    save(HERE/'gallery/index.json',out)
if __name__=='__main__':main()
