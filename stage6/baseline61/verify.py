"""Confirm the native metrics independently from PNGs and the target list.
Uses the recorded component bounding boxes, not full-image component indices.
"""
from evaluate import *
import collections
def verify_block(b,labels,mark,field):
    x,y,w,h,area=(int(b[k]) for k in ('x','y','width','height','area'))
    rect=np.s_[y:y+h,x:x+w]
    v=np.uint8(labels[rect]==(2 if b['kind']=='HE' else 4))
    _,parts=cv2.connectedComponents(v,connectivity=8)
    counts=np.bincount(parts.ravel())
    j,=[i for i in range(1,len(counts)) if counts[i]==area and cv2.boundingRect(np.uint8(parts==i))==(0,0,w,h)]
    target=parts==j
    assert int(b['hit'])==np.count_nonzero(mark[rect]&target)
    assert int(b['outside_field'])==np.count_nonzero((~field[rect])&target)
    assert int(b['miss_px'])==area-int(b['hit'])
    assert int(b['missed'])==int(int(b['hit'])==0)
    return True
def extra(group,photos):
    ids=sorted({b['id'] for b in group})
    stat=component_stats(group)
    scores=[]
    for k in ids:
        picked=[b for b in group if b['id']==k]
        scores.append(sum(b['hit'] for b in picked)/sum(b['area'] for b in picked))
    return dict(photos=len(ids),all_missed_photos=scores.count(0),mean_photo_coverage=sum(scores)/len(scores),
        outside_field_percent_of_fn=stat['outside_field']/stat['miss_px'] if stat['miss_px'] else 0,
        inside_coverage=stat['hit']/max(1,stat['area']-stat['outside_field']),
        majority_outside=sum(b['outside_field']*2>b['area'] for b in group),
        fully_inside=component_stats([b for b in group if b['outside_field']==0]),
        nearly_inside=component_stats([b for b in group if b['outside_field']<=.05*b['area']]),
        missed_area_fraction_all_fn=stat['miss_px']/sum(p['fn'] for p in photos),
        normalized_fn_share=sum(b['miss_px']/b['long_side']**2 for b in group)/sum(p['fn']/p['width']**2 for p in photos))
def main():
    release=read(ROOT/'stage5/stable56/release_manifest.json')
    for p,h in release.items():assert sha(ROOT/p)==h
    stable=sha(ROOT/'stage5/stable56/stable.json')
    assert stable=='21d15380598da590177deca47b8d69a62ca1b7302de20adc91521f75e594fa33'
    photos=load_csv(H/'photos.csv')
    blocks=load_csv(H/'lesions.csv')
    expected={(r['id'],r['kind'],r['index']):r for r in load_csv(SRC/'components60.csv')}
    pairs={r['id']:r for r in load_csv(SRC/'pairs60.csv')}
    assert len(photos)==len(pairs)==len(set(p['id'] for p in photos))==60
    assert len(blocks)==len(expected)==len(set((b['id'],b['kind'],b['index']) for b in blocks))==100
    dsc=[]
    for p in photos:
        k=p['id']
        dest=H/'runs'/k
        r=pairs[k]
        assert sha(ROOT/r['image'])==r['sha256']==read(dest/'done.json')['source']
        assert sha(ROOT/r['annotation'])==r['mask_sha256']
        assert sha(dest/'stable_native.png')==p['mask_sha256']
        assert read(dest/'done.json')['config']==stable
        assert read(dest/'summary.json')['primary']=='balanced_ML'
        with Image.open(ROOT/r['annotation']) as im:labels=np.asarray(im)
        mark=cv2.imdecode(np.fromfile(dest/'stable_native.png',dtype=np.uint8),cv2.IMREAD_GRAYSCALE)>0
        field=cv2.imdecode(np.fromfile(dest/'field.png',dtype=np.uint8),cv2.IMREAD_GRAYSCALE)>0
        assert not np.any(mark&~field)
        overlap=np.bincount(labels[mark],minlength=5)
        assert int(overlap[0])==int(p['fp']) and int(sum(overlap[1:]))==int(p['tp'])
        assert int(p['fn'])==int(np.count_nonzero(labels[~mark]))
        dsc.append(1-np.count_nonzero((labels>0)^mark)/(np.count_nonzero(labels)+np.count_nonzero(mark)))
        assert abs(dsc[-1]-float(p['dice']))<1e-9
        for b in [b for b in blocks if b['id']==k]:
            orig=expected[k,b['kind'],b['index']]
            assert all(int(b[col])==int(orig[col]) for col in ['x','y','width','height','area'])
            verify_block(b,labels,mark,field)
    data=read(H/'summary.json')
    assert abs(float(np.mean(dsc))-data['dice'])<1e-10
    docs=[read(H/'eval'/(p['id']+'.json')) for p in photos]
    rs=[b for doc in docs for b in doc['blocks']]
    ps=[doc['photo'] for doc in docs]
    info=dict(images=len(photos),components=len(blocks),stable=stable,release_files=len(release),
              resolutions=dict(collections.Counter(p['width'] for p in photos)))
    for k in ['HE','SE']:
        group=[b for b in blocks if b['kind']==k]
        assert sum(int(b['hit']) for b in group)/sum(int(b['area']) for b in group)==data[k]['large']['coverage']
        info[k]=extra([b for b in rs if b['kind']==k],ps)
    info['files']={p:sha(H/p) for p in ['photos.csv','lesions.csv','summary.json','run.py','evaluate.py','verify.py']}
    json_save(H/'verified.json',info)
    print('Verified',info['images'],'photos,',info['components'],'components',info['resolutions'])
if __name__=='__main__':main()
