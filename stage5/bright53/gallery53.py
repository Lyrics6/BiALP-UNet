from trial53 import *
def gallery53():
    fx.prior.init()
    sources={r['image_id']:r for r in cases51()}
    target=D53/'gallery'
    target.mkdir(exist_ok=True)
    ll=get(R53/'combined_lesions.json')
    rows=get(R53/'combined_photos.json')
    tiny=[r for r in ll if r['kind']=='EX' and r['scale']=='tiny' and r['base']==0 and 4*r['standard_V']>=r['size']]
    hit=max(tiny,key=lambda r:r['standard_V']/r['size'])
    missed=max([r for r in ll if r['kind']=='EX' and r['scale']=='tiny' and r['standard_V']==0],key=lambda r:r['size'])
    fp=max([r for r in rows if r['role']=='round_holdout'],key=lambda r:r['native']['standard']['V']['new_fp'])
    cut=get(R53/'verifier_selection.json')['cuts']['standard']['V']
    gallery=[]
    for i,case in enumerate([hit,missed,fp]):
        rid=case['id']
        a,t,gt,labels,f,base=readv53(sources[rid],'native')
        added=np.zeros_like(f)
        added.ravel()[t['idx'][t['score']>cut]]=True
        if i<2:
            _,ids,_,centers=cv2.connectedComponentsWithStats(np.uint8(labels['EX']))
            x,y=centers[case['index']]
            reg=(ids==case['index'])&f
            assert reg.sum()==case['size'] and (reg&added).sum()==case['standard_V']
            n=int((reg&added).sum())
            caption=f"目标标注覆盖 {n} / {case['size']} 像素"
        else:
            count,ids,stat,centers=cv2.connectedComponentsWithStats(np.uint8(added))
            j=1+int(np.argmax(stat[1:,4]))
            x,y=centers[j]
            caption=f"本图新增 {int(added.sum()):,} 个误报像素，展示最大新增区域"
        rad=max(28,round(max(f.shape)*(.021 if i<2 else .04)))
        x=int(np.clip(round(x),rad,f.shape[1]-rad))
        y=int(np.clip(round(y),rad,f.shape[0]-rad))
        sl=np.s_[y-rad:y+rad,x-rad:x+rad]
        with Image.open(sources[rid]['image_path']) as im:rgb=np.asarray(im.convert('RGB'))[sl]
        for j,marks in enumerate([[],[(gt,[255,220,65])],[(base,[0,238,222])],[(base,[0,238,222]),(added,[255,73,155])]]):
            out=rgb.copy()
            for mask,col in marks:
                q=mask[sl]
                out[q]=.2*out[q]+.8*np.array(col)
            Image.fromarray(out).resize((360,360),Image.Resampling.NEAREST).save(target/f'{i}_{j}.png')
        gallery.append(dict(id=rid,x=x,y=y,radius=rad,caption=caption))
    save(R53/'gallery.json',gallery)
    print(gallery)
if __name__=='__main__':gallery53()
