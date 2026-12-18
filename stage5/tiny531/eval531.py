"""Use the same pixel and original-object scoring as 5.3, referenced to V standard."""
from select531 import *
write531=bind53(write53,R53=OUT)
def check531():
    design531()
    cfg=get(OUT/'selection.json')
    assert cfg['code']==sha(ROOT/'select531.py') and cfg['design']==sha(ROOT/'design.json')
    return cfg
def eval531():
    fx.prior.init()
    cfg=check531()
    ref={r['id']:{g:dict(balanced=r[g]['standard']['V']) for g in GRIDS} for r in get(R53/'combined_photos.json')}
    old={(r['id'],r['kind'],r['index']):dict(balanced=r['standard_V'],size=r['size'],scale=r['scale']) for r in get(R53/'combined_lesions.json')}
    assess=bind53(assess53,read53=read531,responses53=responses531,MODES53=MODES)
    rows=[];ll=[]
    start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        for i,(r,objs) in enumerate(pool.map(lambda r:assess(r,cfg,ref,old),cases51()),1):
            rows.append(r)
            ll.extend(objs)
            if i%20==0 or i==1:print(i,round(time.monotonic()-start,1))
    assert len(ll)==len(old)==3410 and len(rows)==len(ref)==116
    save(OUT/'photos.json',rows)
    save(OUT/'lesions.json',ll)
    write531('photos.csv',[dict(id=r['id'],role=r['role'],mode=m,arm=k,grid=g,**r[g][m][k]) for r in rows for m in MODES for g in GRIDS for k in ALL531])
    write531('lesions.csv',ll)
    print('done')
if __name__=='__main__':eval531()
