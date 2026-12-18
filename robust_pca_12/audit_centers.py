"""Historical diagnostic only. Do not tune the flag or displacement on these labels."""
from quality import *
def summary(rows):
    out=dict(n=len(rows))
    for i,name in enumerate(['od','fovea']):
        x=np.array([[r['old'][i],r['new'][i]] for r in rows])
        large=np.array([r['old'][i]>.05*r['diameter'] for r in rows])
        updated=np.array([r['new'][i]>.05*r['diameter'] for r in rows])
        flagged=np.array([r['risk'][i]>=.5 for r in rows])
        out[name]=dict(mean=x.mean(axis=0).tolist(),median=np.median(x,axis=0).tolist(),worst=x.max(0).tolist(),
            large=int(large.sum()),after_large=int(updated.sum()),flagged=int(flagged.sum()),
            caught=int((flagged&large).sum()),false_alerts=int((flagged&~large).sum()),misses=int((~flagged&large).sum()))
    return out
def main():
    ref=get(ROOT/'quality_reference.json')
    out=[]
    for r in teacher():
        v=get(ROOT/'views'/(r['image_sha256']+'.json'))
        p=np.array([[r[k+'_x'],r[k+'_y']] for k in ('od','fovea')],float)
        c=centers(v,p,ref)
        true=np.array([[r['gt_'+k+'_x'],r['gt_'+k+'_y']] for k in ('od','fovea')],float)
        errors=lambda x:np.linalg.norm(np.array(x)-true,axis=1).tolist()
        assert abs(v['diameter']-float(r['estimated_fov_diameter']))<1e-4
        out.append(dict(id=r['image_id'],split=r['original_split'],duplicate=r['duplicate_of'],old=errors(p),new=errors(c['corrected']),
                        risk=c['risk'],diameter=c['diameter']))
    result={k:summary([r for r in out if r['split']==k]) for k in ('validation','development')}
    result.update(unique=summary([r for r in out if not r['duplicate']]),case081=next(r for r in out if r['id']=='IDRiD_081'))
    print(result)
    save(ROOT/'centers.json',dict(summary=result,rows=out))
if __name__=='__main__':main()
