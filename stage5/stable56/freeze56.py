"""5.6 release gate. Keep the full ranked development shortlist and all review checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'fusion55'))
from summary55 import *
D56=Path(__file__).resolve().parent
def review56(cfg,stats):
    rule=get(D55/'design.json')['review']
    results=[]
    for option in cfg['ranking']:
        mode=option['mode'];arm=option['arm']
        k='base' if arm=='base' else mode+'_'+arm
        def delta(g,grid,metric):return stats[g][k][grid][metric]-stats[g]['base'][grid][metric]
        diff=dict(dice44=delta('fresh','aligned','dice'),dice40=delta('lesion_confirm','aligned','dice'),
            dice84=delta('DDR','aligned','dice'),normal_fpr=delta('round_holdout','native','field_fpr'),
            normal_regions=delta('round_holdout','native','components'))
        checks=dict(dice44=diff['dice44']>=-rule['max_group_dice_drop'],dice40=diff['dice40']>=-rule['max_group_dice_drop'],
            dice84=diff['dice84']>=0,normal_fpr=diff['normal_fpr']<=rule['max_normal_added'],normal_regions=diff['normal_regions']<=rule['max_components_added'])
        results.append(dict(method=k,mode=mode,arm=arm,passed=all(checks.values()),failed=[j for j in checks if not checks[j]],changes=diff,dev=option['mean_dice']))
    return results
def freeze56(main=None):
    cfg=checked55()
    stats=get(R55/'summary.json')
    options=review56(cfg,stats)
    automatic=next(q for q in options if q['passed'])
    chosen=next(q for q in options if q['passed'] and q['method']==main) if main else automatic
    k=chosen['method']
    methods=list(dict.fromkeys(['base','balanced_H','balanced_M','balanced_L','balanced_HML','balanced_ML',k]))
    save(D56/'review.json',dict(rules=get(D55/'design.json')['review'],shortlist=options))
    save(D56/'results.json',{key:{group:stats[group][key] for group in ROLES52} for key in methods})
    selected=dict(version='5.6',main=k,mode=chosen['mode'],arm=chosen['arm'],baseline='AC + 5.4 limit',
        gate=sha(D55/'design.json'),selection=sha(R55/'selection.json'),review=sha(D56/'review.json'),summary=sha(R55/'summary.json'),
        branch_settings={k:v for k,v in cfg['branches'][chosen['mode']].items() if k in chosen['arm']},
        limit54=sha(RES54/'limit_selection.json'),models=cfg['models'],basic=sha(D56.parents[1]/'basic_fusion'/'runtime_manifest.json'),
        controls=['AC','C','BC','limit'],status='coursework_internal_review')
    selected['automatic_choice']=automatic['method']
    selected['review_choice']=chosen['method']!=automatic['method']
    selected['profiles']=[q['method'] for q in options if q['passed'] and q['method'] in {chosen['method'],automatic['method'],'balanced_ML'}]
    lock(D56/'stable.json',selected)
    print('choice',chosen)
    print('shortlist',[(o['method'],o['failed']) for o in options])
def stable56():
    cfg=checked55()
    q=get(D56/'stable.json')
    assert q['gate']==sha(D55/'design.json') and q['selection']==sha(R55/'selection.json')
    assert q['review']==sha(D56/'review.json') and q['limit54']==sha(RES54/'limit_selection.json')
    assert q['basic']==sha(D56.parents[1]/'basic_fusion'/'runtime_manifest.json')
    assert q['models']==cfg['models']
    passed=[p['method'] for p in get(D56/'review.json')['shortlist'] if p['passed']]
    assert passed[0]==q['automatic_choice'] and q['main'] in q['profiles'] and set(q['profiles'])<=set(passed)
    return q,cfg
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--main',default=None)
    freeze56(parser.parse_args().main)
