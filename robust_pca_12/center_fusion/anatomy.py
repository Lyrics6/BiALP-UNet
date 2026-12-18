"""Two anatomic estimates from low-risk network pseudo-targets, no manual coordinates."""
from evidence import *
def source(d):
    o,p=np.asarray(d['points'])
    r,s=d['radius'],d['side']
    w,h=d['size']
    x=(o-[w/2,h/2])*[s,1]/r
    y=(p-o)*[s,1]/r
    z=np.sqrt(np.clip(np.array(d['density']),0,.5))
    return x,z.ravel(),y
def fit(x,z,y):
    def ridge(X,mu):
        offset=X.mean(0)
        X=X-offset
        coef=X.T@np.linalg.solve(X@X.T+mu*np.eye(len(X)),y-y.mean(0))
        return offset,coef
    x0,a=ridge(x,.03)
    z0,b=ridge(z,1.)
    return dict(x0=x0,a=a,z0=z0,b=b,center=y.mean(0))
def anatomical(d,params):
    x,z,_=source(d)
    mu=params['center']
    od=mu+(x-params['x0'])@params['a']
    density=mu+(z-params['z0'])@params['b']
    f=d['arc']
    # Modest adjustment by the direct axis only with paired, coherent branches.
    if f['accepted']:
        u,v=f['axis_coefficients']
        density[1]+=.25*f['confidence']*np.clip(u+v*density[0]-density[1],-.10,.10)
    return od,density
def build():
    keep=[]
    for item in info():
        d=get(OUT/'vessels'/(item['sha']+'.json'))
        if d['stage']['risk'][1]<.5:
            keep.append((item['sha'],d))
    keep.sort(key=lambda t:t[0])
    assert len(keep)==369
    x,z,y=[np.stack(g) for g in zip(*[source(d) for _,d in keep])]
    residual=[]
    for fold in range(5):
        mask=np.arange(len(x))%5!=fold
        q=fit(x[mask],z[mask],y[mask])
        for j in np.where(~mask)[0]:
            od,vessel=anatomical(keep[j][1],q)
            residual.append([np.linalg.norm(est-y[j]) for est in [q['center'],od,vessel]])
    params=fit(x,z,y)
    if (OUT/'anatomy.npz').exists():
        with np.load(OUT/'anatomy.npz') as archive:
            for key in params:assert np.allclose(params[key],archive[key])
    else:
        np.savez(OUT/'anatomy.npz',**params)
    data=dict(code=sha(Path(__file__)),model=sha(OUT/'anatomy.npz'),pseudo_targets=[s for s,d in keep],
              inputs='low-risk network predictions. No manual labels',cv_mean_error_units_of_radius=dict(zip(['constant','disc','vessel'],np.mean(residual,axis=0).round(7).tolist())))
    lock(OUT/'reference.json',data)
    print(data['cv_mean_error_units_of_radius'])
if __name__=='__main__':build()
