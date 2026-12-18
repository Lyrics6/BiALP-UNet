"""Reconcile single-image runs and native batch outputs. Check both component ablations."""
from selection65 import NAMES
from core65 import *
R=D/'release'
def main():
    replay=[]
    for k in ('002','147'):
        src=D/('check'+k)
        info=get(src/'result.json')
        for a in NAMES[1:]:
            f=src/('stage65_'+a+'.png')
            path=R/a/('TJDR_train_'+k+'.png')
            diff=int(np.sum(mask_at(f)!=mask_at(path)))
            assert not diff
            if a not in ('area','dots'):
                assert np.array_equal(mask_at(f),mask_at(D/('run'+k)/f.name))
            replay.append(dict(image=k,arm=a,different_pixels=diff,sha=sha(f),fold=info['fold'],source=info['source']))
    dump(R/'replay.json',replay)
    got={r['arm']:r for r in get(R/'metrics.json')}
    prior={r['arm']:r for r in get(D/'gated/metrics.json')}
    for a,b in dict(base='base',guard='guard',balanced='recommended',recall='recall',boost='boost',dots='recommended_dots',area='boost_area').items():
        assert all(got[a][k]==v for k,v in prior[b].items() if k!='arm')
    assert all(len(list((R/a).glob('*.png')))==60 for a in NAMES[1:])
    assert len(get(R/'replay.json'))==14
    assert len(table(R/'objects.csv'))==2165*len(NAMES)
    assert len(table(R/'photos.csv'))==212*len(NAMES)
    assert '@@DATA@@' not in (D/'index.html').read_text('utf8')
    srcs=['selection65.py','gated65.py','adaptive65.py','blend65.py','propose65.py','fit65.py','infer65.py','repair65.py','patches65.py','run_image.py','repair.pt','release/metrics.json','release/training.csv','release/verified.json','release/replay.json']
    dump(R/'selected.json',dict(recommendation='joint',baseline='6.4 balanced ABC',union=['dots','area'],output='stage65_joint.png',models=['HI1024','HIDEF1024','HIDEF0'],development='TJDR train 60 OOF, reviewed for model choice',variants=NAMES,sha256={s:sha(D/s) for s in srcs}))
    print('OK',get(R/'verified.json'),len(replay))
if __name__=='__main__':main()
