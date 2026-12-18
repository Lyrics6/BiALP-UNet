from evaluate import *
out=D/'BCD';out.mkdir(exist_ok=True)
show=D/'gallery';show.mkdir(exist_ok=True)
photos=rows(D/'photos.csv')
counts={(r['id'],r['arm']):r for r in photos}
def export(rec):
    k=rec['key']
    centers,f,old,hp=files(rec)
    pred=mask(f)
    with np.load(U/(k+'.npz')) as z:
        l,t,r,b=map(int,z['crop']);votes=z['cuts']
    sl=np.s_[t:b,l:r]
    before=pred[sl].copy()
    gt=np.zeros_like(pred)
    for _,g in truth(rec):gt|=g
    pred[sl]&=(votes&(1<<ARMS.index('BCD')))==0
    dest=out/(k+'.png')
    Image.fromarray(np.uint8(pred)*255).save(dest,compress_level=3)
    saved=mask(dest)
    refrow=counts[k,'BCD']
    assert np.array_equal(saved,pred) and saved.sum()==int(refrow['tp'])+int(refrow['fp']) and saved[gt].sum()==int(refrow['tp'])
    if k in ('TJDR_train_002','IDRiD_186'):
        assert np.array_equal(saved,mask(D/('check'+k[-3:])/'stage651_BCD.png'))
    if rec['role']=='IDRiD':
        manual=mask(official[rec['label']+'_OD'])[sl]
        contour=cv2.findContours(manual.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        for i,arm in enumerate(ARMS):
            active=before&((votes&(1<<i))==0)
            overlay=np.zeros((*active.shape,4),dtype=np.uint8)
            overlay[active&~gt[sl]]=[255,47,121,203]
            overlay[active&gt[sl]]=[53,255,157,210]
            overlay[~active&gt[sl]]=[255,172,65,209]
            cv2.drawContours(overlay,contour,-1,(60,240,252,255),max(2,(r-l)//210))
            Image.fromarray(overlay).save(show/(k+'_'+arm+'.png'),compress_level=2)
            assert int((active&~gt[sl]&manual).sum())==int(counts[k,arm]['od_fp'])
        return dict(id=k,l=l,t=t,width=r-l,height=b-t,w=gt.shape[1],m={arm:int(counts[k,arm]['od_fp']) for arm in ARMS})
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        gallery=[x for x in pool.map(export,records) if x]
    assert len(gallery)==15
    gallery.sort(key=lambda r:-r['m']['joint'])
    (D/'gallery.json').write_text(json.dumps(gallery,indent=1))
    print('checked 227 BCD masks, 240 overlays and both single-image replays')
