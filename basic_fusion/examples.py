"""Geometric replay and spatially paired response maps on the five difficult examples."""
from pipeline import Renderer,choose,MODES,BASE
from stages import *
from calibration import settings,score_maps
from calibrate import full
from PIL import Image
from collections import Counter

HERE=BASE/'basic_center_comparison'
EXAMPLES=RUN/'examples'
NAMES=dict(full='proposals',original='original',automatic='fusion',selective='selective',stage1='stage1')

def check_coordinates():
    records=list(csv.DictReader((HERE/'paired_413.csv').open(encoding='utf-8-sig')))
    table=get(HERE/'replay_check.json')
    result=[]
    data={}
    for r in records:
        h=r['photo_sha256']
        path=HERE/'predictions'/(h+'.json')
        assert table['predictions'][h]==sha(path)
        d=get(path)
        for mode,key in NAMES.items():
            exp=[[float(r[key+'_'+c+'_'+axis]) for axis in ('x','y')] for c in ('od','fovea')]
            assert np.array_equal(choose(d,mode),exp)
        pts=choose(d)
        result.append(dict(image_id=r['image_id'],od_x=pts[0,0],od_y=pts[0,1],fovea_x=pts[1,0],fovea_y=pts[1,1],
            mode='full',proposal_applied=d['status']!='retain',conflicting_cues=d['status']=='review_only',source_sha256=h))
        if d['status']!='retain':
            id=r['image_id'].replace('IDRiD_','teacher_')
            actual=get(RUN/'centers'/(id+'.json'))
            assert np.allclose(choose(actual),pts,rtol=0,atol=.001)
            data[id]={k:float(r[k]) for k in ['original_fovea','proposals_fovea','original_joint_aligned','proposals_joint_aligned']}
            data[id]['status']=d['status']
    assert len(data)==5 and len(records)==413
    with (HOME/'centers_413.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print('Controls match all 413 input files. Additional corrections:',list(data))
    return data

def controls():
    threadpool_limits(limits=1)
    renderer=Renderer(threads=2)
    model=Background()
    for r in cases():
        if r['role']!='geometry_example':continue
        id=r['image_id']
        folder=EXAMPLES/id
        folder.mkdir(exist_ok=True,parents=True)
        coord=RUN/'centers'/(id+'.json')
        d=get(coord)
        view=STAGES/'views'/(r['sha256']+'.json')
        assert sha(r['image_path'])==r['sha256']
        stamp=dict(before='original',photo=r['sha256'],centers=sha(coord),views=sha(view),model=sha(STAGES/'design_ready.json'))
        if (folder/'original.json').exists():
            prev=get(folder/'original.json')
            assert prev['inputs']==stamp and prev['archive']==sha(folder/'original.npz')
            continue
        with Image.open(r['image_path']) as f:a=renderer.process(f.convert('RGB'),d,'original')
        out=model.predict(a,get(view))
        np.savez_compressed(folder/'original.npz',**pack(a,out))
        save(folder/'original.json',dict(inputs=stamp,archive=sha(folder/'original.npz')))
        print('Original baseline',id,flush=True)

def compare():
    info=check_coordinates()
    q,n,_=params=settings()
    for r in cases():
        if r['role']!='geometry_example':continue
        id=r['image_id']
        folder=EXAMPLES/id
        with np.load(folder/'original.npz') as z:a=dict(z)
        b=read_new(r)
        new,_=prepared(r,['filled','matrix','centers'])
        before,after=[full(score_maps(x,params)[0]['both']/q['both'],x['fov']) for x in [a,b]]
        M=b['matrix']@np.linalg.inv(a['matrix'])
        def warp(x,nearest=False):
            return np.array(preprocess.warp(Image.fromarray(x),M,(1024,762),nearest))
        common=(warp(a['fov'].astype('uint8'),True)>0)&b['fov']
        # Keep the displayed samples on the same nearest-neighbour grid as the binary comparison.
        pre=warp(before,True)
        before_mask=warp((before>1).astype('uint8'),True)>0
        vals=info[id]
        vals.update(before_area=float(before_mask[common].mean()),after_area=float((after[common]>1).mean()),
            difference=float((before_mask[common]!=(after[common]>1)).mean()),shared_pixels=int(common.sum()))
        y,x=np.nonzero(common)
        box=(min(x),min(y),max(x)+1,max(y)+1)
        def draw(array,name):
            Image.fromarray(array).crop(box).save(folder/(name+'.png'))
        draw(new['filled'],'filled')
        for name,score in [('before',pre),('after',after)]:
            heat=cv2.applyColorMap(np.uint8(np.clip(score*127.5,0,255)),cv2.COLORMAP_INFERNO)[:,:,::-1].copy()
            heat[~common]=0
            draw(heat,name)
    save(EXAMPLES/'summary.json',info)
    print('Paired response maps completed')

if __name__=='__main__':
    if '--controls' in sys.argv:
        check_coordinates()
        controls()
    else:compare()
