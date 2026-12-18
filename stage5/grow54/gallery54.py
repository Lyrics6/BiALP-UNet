from limit54 import *
def gallery54():
    cfg,primary=check54()
    fx.prior.init()
    photos={r['image_id']:r for r in cases51()}
    rows=get(RES54/'photos.json')
    limits={q['id']:q for q in get(RES54/'limit_photos.json')}
    ddr=[r for r in rows if r['role']!='round_holdout']
    def change(r):return limits[r['id']]['aligned']['dice']-r['aligned']['AC']['dice']
    gallery=D54/'gallery'
    gallery.mkdir(exist_ok=True)
    rec=[]
    for i,r in enumerate([max(ddr,key=change),min(ddr,key=change),max([q for q in rows if q['role']=='round_holdout'],key=lambda q:q['native'][primary]['new_fp'])]):
        rid=r['id']
        photo=photos[rid]
        y,_,f=truth52(photo,field44(rid),'native')
        idx,masks=read54(photo,'native')
        level=limits[rid]['level']
        def expand(name):
            t=np.zeros_like(f)
            t.ravel()[idx[masks[name]]]=1
            return t
        ac,full,limit=[expand(k) for k in ('AC','bright1',LEVELS[level])]
        assert int((limit&~ac).sum())==limits[rid]['native']['new_tp']+limits[rid]['native']['new_fp']
        z=(limit&~ac&y) if i==0 else (limit&~ac&~y) if i==1 else (full&~limit)
        if not z.any():z=full&~ac
        radius=round(max(f.shape)*.039)
        smooth=cv2.boxFilter(np.uint8(z),cv2.CV_32F,(radius,radius),normalize=False,borderType=cv2.BORDER_CONSTANT)
        cy,cx=np.unravel_index(smooth.argmax(),smooth.shape)
        cy,cx=[int(np.clip(t,radius,h-radius)) for t,h in zip([cy,cx],f.shape)]
        sl=np.s_[cy-radius:cy+radius,cx-radius:cx+radius]
        im=rgb531(photo['image_path'])[sl]
        for j,mask in enumerate([None,y,ac,full,limit]):
            rgb=im.copy()
            def mark(m,col):
                q=m[sl]
                rgb[q]=.3*rgb[q]+.7*np.array(col)
            if j==1:mark(y,[255,222,45])
            if j>1:
                mark(ac,[0,238,222])
                mark(mask&~ac,[255,62,151])
            Image.fromarray(rgb).resize((360,360),Image.Resampling.NEAREST).save(gallery/f'{i}_{j}.png')
        rec.append(dict(id=rid,x=cx,y=cy,radius=radius,level=level,old=r['aligned']['AC'].get('dice'),new=limits[rid]['aligned'].get('dice'),
            extra=int((full&~ac).sum()),limited=int((limit&~ac).sum())))
    save(RES54/'gallery.json',rec)
    print(rec)
if __name__=='__main__':gallery54()
