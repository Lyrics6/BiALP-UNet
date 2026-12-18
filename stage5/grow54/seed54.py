"""Second pre-evaluation test of seeds for the winning bright-score branch."""
from select54 import *
SEEDS=['AC_seed','confirm_C','confirm_BC','confirm_either','confirm_both','C_seed','BC_seed']
def selected54():
    cfg=get(RES54/'selection.json')
    assert cfg['design']==sha(D54/'design.json') and cfg['code']==sha(D54/'select54.py')
    assert cfg['primary']=='bright'
    return cfg
def seed_growth(idx,masks,t,shape,low):
    ac,c,b=[masks[k] for k in ['AC','C','BC']]
    seeds=[ac,ac&c,ac&b,ac&(c|b),ac&c&b,c,b]
    scores=np.rint(t['x'][:,0].astype('f')*1000)
    weak=np.zeros(len(idx),bool)
    weak[np.searchsorted(idx,t['idx'][scores>low])]=True
    graph=Lattice(idx,shape)
    result={}
    for k,seed in zip(SEEDS,seeds):
        fixed=c if k=='C_seed' else b if k=='BC_seed' else ac
        result[k]=fixed|graph.grow(seed,weak)
    assert np.all(result['AC_seed']>=masks['bright'+str(LOW['bright'].index(low))])
    return result
def extended54(r,g,shape,cfg):
    idx,masks=read54(r,g)
    fp=CACHE/r['image_id']/(g+'.npz')
    assert sha(fp)==get(CACHE/r['image_id']/'signals.json')[g]
    with np.load(fp) as z:t=dict(z)
    seeds=seed_growth(idx,masks,t,shape,LOW['bright'][int(cfg['chosen']['bright'][-1])])
    return idx,{**make54(masks,cfg['spec']),**seeds}
def select_seed54():
    fx.prior.init()
    policy=design54()
    cfg=selected54()
    def read_dev(r):
        assert r['role']=='lesion_dev'
        info=[]
        for g in GRIDS:
            y,labels,f=truth52(r,field44(r['image_id']),g)
            idx,masks=extended54(r,g,f.shape,cfg)
            info.append(({k:masks[k] for k in ['AC','bright']+SEEDS},y.ravel()[idx],int(y.sum()),int(f.sum()-y.sum())))
        n,lab,stat,_=cv2.connectedComponentsWithStats(np.uint8(labels['EX']))
        size=np.bincount(lab[f&labels['EX']],minlength=n)
        use=(size>0)&(2*np.sqrt(stat[:,4]/np.pi)*960/max(f.shape)<=3)
        return info,lab.ravel()[idx],size,use
    with ThreadPoolExecutor(3) as pool:data=list(pool.map(read_dev,ordered45()[:80]))
    stats=estimate54(data,{k:[k] for k in ['AC','bright']+SEEDS})
    ac=stats['AC']
    assert ac['hits']==547 and ac['quarter']==463
    eligible=[]
    for k,p in stats.items():
        extra=max(p['fpr_a']-ac['fpr_a'],p['fpr_n']-ac['fpr_n'])
        p['extra_fpr']=extra
        if k not in ['C_seed','BC_seed','AC'] and extra<=policy['budget'] and p['aligned']>=ac['aligned'] and p['native']>=ac['native']:eligible.append(k)
        print(k,round(p['dice'],6),p['hits'],p['quarter'],round(extra,6))
    primary=max(eligible,key=lambda k:(stats[k]['dice'],stats[k]['quarter'],-stats[k]['extra_fpr']))
    print('primary',primary)
    lock(RES54/'seed_choice.json',dict(code=sha(__file__),first=sha(RES54/'selection.json'),primary=primary,eligible=eligible,stats=stats))
    write54('dev_seeds.csv',[dict(method=k,**v) for k,v in stats.items()])
if __name__=='__main__':select_seed54()
