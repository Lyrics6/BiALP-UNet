"""Stress the downstream stages, fixing network risk before injecting synthetic errors."""
from stages import *
from stress import perturb,TYPES,warp
from calibrate import full,scores,load_calibration

def main():
    threadpool_limits(limits=1)
    model=AlignedBackground()
    q,n=load_calibration()
    rows=[]
    for r in jobs():
        if r['role']!='round_holdout':continue
        a,d=prepared(r)
        raw=read_new(r)
        f=a['fov']
        base=scores(raw,n)
        v=get(STAGES/'views'/(r['sha256']+'.json'))
        for kind in TYPES:
            b,M=perturb(a,v,kind,1 if int(r['sha256'],16)%2==0 else -1)
            # Shift the selected point and its image together, after the fusion is complete.
            test=dict(d,od=b['centers'][0].tolist(),proposed=b['centers'][1].tolist())
            out=model.predict(b,test)
            sv=scores(pack(b,out),n)
            g=b['fov']
            inv=np.linalg.inv(M)
            overlap=(border(f)>10)&(warp(border(g),inv)>10)&full(raw['valid']&raw['valid_new'],f)&(warp((out['valid']&out['valid_new']).astype('f'),inv)>.99)
            assert overlap.sum()>.55*f.sum()
            row=dict(id=r['image_id'],kind=kind,common=int(overlap.sum()),flips={})
            for k in KEYS:
                x=full(base[k],f)[overlap]/q[k]
                z=warp(full(sv[k],g),inv)[overlap]/q[k]
                row['flips'][k]=float(((x>1)!=(z>1)).mean())
            rows.append(row)
        if len(rows)%12==0:print('Stress trials',len(rows),flush=True)
    assert len(rows)==96
    summary={kind:{k:float(np.mean([r['flips'][k] for r in rows if r['kind']==kind])) for k in KEYS} for kind in TYPES}
    save(RUN/'results/stress.json',dict(summary=summary,rows=rows,source=sha(STAGES/'stress.py'),code=sha(__file__)))
    print(summary)
if __name__=='__main__':main()
