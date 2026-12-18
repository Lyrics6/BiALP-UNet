"""Count new connected regions at original resolution under the primary threshold."""
from tiny44 import *
def native44(r,model43):
    rid=r['image_id']
    a,info,shape,ctx,s=readcase(r)
    pred,_=combine(ctx,s,estimate(model43,ctx,s,'cuda'))
    w,h,l,b=info
    native=cv2.resize(pred['ABC'][b:b+h,l:l+w],shape,interpolation=cv2.INTER_LINEAR)>.675
    f=np.asarray(Image.fromarray(a['fov'].astype('uint8')).transform(shape,Image.Transform.AFFINE,
          tuple(a['matrix'][:2].ravel()),resample=Image.Resampling.NEAREST))>0
    return shape,native,f
def analyze44(r,data,cfg):
    rid=r['image_id']
    shape,base,f=data
    y=np.zeros_like(f)
    if r['role']!='round_holdout':
        row=r if r['role']=='fresh' else fx.prior.dd[rid]
        for k in ['MA','HE','EX','SE']:
            with Image.open(row['annotations'][k]) as im:y|=np.asarray(im.convert('L'))>0
    primary=cfg['primary']
    z=cv2.resize(maps44(rid)[primary],shape,interpolation=cv2.INTER_LINEAR)
    rec=dict(id=rid,role=r['role'])
    for m in ['tight','matched','dice']:
        v=(z>cfg['cuts'][m][primary])&~base&f
        n,ids,stats,_=cv2.connectedComponentsWithStats(np.uint8(v))
        tp=np.bincount(ids[y&v],minlength=n)[1:]
        s=stats[1:,4]
        rec[m]=dict(components=n-1,false_regions=int((tp==0).sum()),touch=int((tp>0).sum()),
          quarter_positive=int((tp>=.25*s).sum()),extra_pixels=int(s.sum()),positive_pixels=int(tp.sum()))
    return rec
def main():
    cfg=get(R44/'selection.json')
    fx.prior.init()
    torch.set_num_threads(1)
    net=model('cuda')
    cases=[r for r in sets44()[1] if r['role']!='lesion_dev']
    rows=[]
    with ThreadPoolExecutor(2) as pool:
        waiting=[]
        for i,r in enumerate(cases):
            waiting.append(pool.submit(analyze44,r,native44(r,net),cfg))
            if len(waiting)>2:rows.append(waiting.pop(0).result())
            if i%20==0:print(i)
        rows.extend(w.result() for w in waiting)
    summary={}
    for role in ROLES44[1:]:
        rr=[x for x in rows if x['role']==role]
        summary[role]={m:{key:float(np.mean([r[m][key] for r in rr])) for key in rr[0][m]} for m in ['tight','matched','dice']}
        print(role,summary[role]['matched'])
    save(R44/'regions.json',dict(primary=cfg['primary'],summary=summary,rows=rows))
if __name__=='__main__':main()
