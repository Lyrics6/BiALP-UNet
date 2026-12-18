from freeze56 import *
def gallery56():
    fx.prior.init()
    stable,cfg=stable56()
    sources={r['image_id']:r for r in cases51()}
    rr=get(R55/'photos.json')
    ll=get(R55/'lesions.json')
    out=D56/'gallery'
    out.mkdir(exist_ok=True)
    key=stable['main']
    targets=[]
    for kind in ['MA','HE']:
        t=max([v for v in ll if v['kind']==kind and v['base']==0],key=lambda q:q[key])
        targets.append(t)
    targets.append(max([v for v in ll if v['kind'] in ['EX','SE']],key=lambda q:q['balanced_L']-q['base']))
    targets.append(max([r for r in rr if r['role']=='round_holdout'],key=lambda q:q['native'][key]['new_fp']))
    targets.append(max([v for v in ll if v['kind']=='HE' and v[key]==0],key=lambda q:q['size']))
    records=[]
    for i,row in enumerate(targets):
        rid=row['id'];r=sources[rid]
        t,y,masks,f,base=data55(r,'native')
        signals=picks55(cfg,stable['mode'],t['z'])
        def branch(k):
            p=np.zeros_like(base)
            p.ravel()[t['idx'][signals[k]]]=True
            return p
        m,l=branch('M'),branch('L')
        assert np.array_equal(base|m|l,np.asarray(Image.open(D56/'masks'/'native'/(rid+'.png')))>0)
        if i!=3:
            _,labels,st,centers=cv2.connectedComponentsWithStats(np.uint8(masks[row['kind']]))
            loc=(labels==row['index'])&f
            assert int(loc.sum())==row['size'] and int((loc&(base|m|l)).sum())==row[key]
            if i<2:cx,cy=centers[row['index']]
            elif i==2:
                extra=np.uint8(l&loc)
                cy,cx=np.unravel_index(cv2.blur(extra.astype('f'),(23,23)).argmax(),f.shape)
            else:
                cy,cx=np.unravel_index(cv2.distanceTransform(np.uint8(loc),cv2.DIST_L2,3).argmax(),f.shape)
            note=f"目标标注覆盖了 {row['base']} → {row[key]} 像素，标注共 {row['size']} 像素"
        else:
            count,lab,st,centers=cv2.connectedComponentsWithStats(np.uint8(l|m))
            cx,cy=centers[1+np.argmax(st[1:,4])]
            note=f"整张正常图新增 {int((m|l).sum()):,} 个误报像素"
        rad=max(32,round(max(f.shape)*[.018,.023,.055,.05,.095][i]))
        cx=int(np.clip(cx,rad,f.shape[1]-rad));cy=int(np.clip(cy,rad,f.shape[0]-rad))
        sl=np.s_[cy-rad:cy+rad,cx-rad:cx+rad]
        rgb=rgb531(r['image_path'])[sl]
        for j in range(4):
            x=rgb.copy()
            def mark(v,color):
                u=v[sl];x[u]=.26*x[u]+.74*np.array(color)
            if j==1:mark(y,[255,213,43])
            if j>=2:mark(base,[0,238,222])
            if j==3:
                mark(l,[151,153,255])
                mark(m,[255,64,144])
            Image.fromarray(x).resize((400,400),Image.Resampling.NEAREST).save(out/f'{i}_{j}.png')
        records.append(dict(id=rid,center=[cx,cy],radius=rad,note=note))
    save(D56/'gallery.json',records)
    print(records)
if __name__=='__main__':gallery56()
