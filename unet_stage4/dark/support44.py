"""Check the weak ring proposals before neural screening in native coordinates."""
from tiny44 import *
def proposal44(r):
    rid=r['image_id']
    d=D44/'cache'/rid
    score=np.load(d/'score.npy')
    ring=np.float32((score>=12)&(score<255))
    near=cv2.dilate(ring,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    shape=get(d/'info.json')['shape']
    a=field44(rid)
    h,w=near.shape
    v=map_to_field(near,(w,h,0,0),shape,a['matrix'],a['fov'])>.5
    ret=dict(id=rid,role=r['role'],fraction=float(v.mean()))
    if r['role']!='round_holdout':
        loc,objects,shape=raw44(r)
        hits=cv2.resize(near,shape,interpolation=cv2.INTER_LINEAR)[loc]>.5
        ret.update(n=len(np.unique(objects)),hit=len(np.unique(objects[hits])))
    return ret
if __name__=='__main__':
    fx.prior.init()
    tiny={r['id'] for r in get(RESULT/'micro_per_photo.json')}
    test=[r for r in sets44()[1] if r['image_id'] in tiny or r['role']=='round_holdout']
    with ThreadPoolExecutor(2) as pool:info=list(pool.map(proposal44,test))
    result=dict(n=sum(x.get('n',0) for x in info),hits=sum(x.get('hit',0) for x in info),
        normal_fraction=float(np.mean([x['fraction'] for x in info if x['role']=='round_holdout'])))
    print(result)
    assert result['n']==854
    save(R44/'support.json',dict(summary=result,rows=info))
