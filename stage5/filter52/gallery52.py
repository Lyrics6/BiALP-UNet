"""Examples chosen by maximum local changes. No tuning."""
from summary52 import *
def gallery52():
    cfg=check52()
    fx.prior.init()
    rows=get(R52/'all_photos.json')
    ls=get(R52/'all_lesions.json')
    sources={r['image_id']:r for r in cases51()}
    imgdir=D52/'gallery'
    imgdir.mkdir(exist_ok=True)
    records=[]
    for i,(k,m,title) in enumerate([('A','center_fp','黄斑中心附近误报减少'),('B','near_fp','血管旁碎片误报减少'),('C','new_tp','填充前原图帮助找回标注'),('D','lost_fp','分类器去掉错误区域'),('ABCD','MA','四项合用误删微小标注')]):
        if i<2:
            row=max(rows[:32],key=lambda r:r['aligned']['base'][m]-r['aligned'][k][m])
        elif i<4:row=max(rows[32:],key=lambda r:r['native'][k][m])
        else:
            counts=Counter(q['id'] for q in ls if q['kind']==m and q['base']>0 and not q[k] and q['balanced'])
            row=next(r for r in rows if r['id']==counts.most_common(1)[0][0])
        rid=row['id']
        r=sources[rid]
        a=field44(rid)
        gt,classes,f=truth52(r,a,'native')
        t=read52(rid,'native')
        prob=np.load(C52/rid/'native_prob.npy')
        def mask(arm):return full52(f.shape,t,choose52(t,prob,arm,cfg))
        base,one,bal=mask('base'),mask(k),mask('balanced')
        change=(base&~one&~gt) if i in [0,1,3] else ((one&~base&gt) if i==2 else (base&~one&bal&classes['MA']))
        if i==0:change&=warp51(np.uint8(fb.sg.dt.FV<15),f.shape[::-1],a)>0
        assert change.any()
        radius=round(max(f.shape)*(.033 if i==4 else .055))
        small=cv2.resize(np.uint8(change)*255,(max(1,f.shape[1]//4),max(1,f.shape[0]//4)),interpolation=cv2.INTER_AREA)
        n=radius//3
        peak=cv2.blur(small.astype('f'),(n,n))
        cy,cx=np.unravel_index(peak.argmax(),peak.shape)
        cy,cx=[int(np.clip(v*4,radius,h-radius)) for v,h in zip([cy,cx],f.shape)]
        sl=np.s_[cy-radius:cy+radius,cx-radius:cx+radius]
        assert change[sl].any()
        with Image.open(r['image_path']) as im:rgb=np.asarray(im.convert('RGB'))[sl]
        for j,v in enumerate([gt,base,one,bal]):
            op=rgb.copy()
            patch=v[sl]
            color=np.array([255,220,34] if j==0 else [22,243,222])
            op[patch]=.25*op[patch]+.75*color
            Image.fromarray(op).resize((360,360),Image.Resampling.NEAREST).save(imgdir/f'{i}_{j}.png')
        records.append(dict(id=rid,arm=k,title=title,center=[cx,cy],radius=radius,changed=int(change[sl].sum())))
    save(R52/'gallery.json',records)
    print(records)
if __name__=='__main__':gallery52()
