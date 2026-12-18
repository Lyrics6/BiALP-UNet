"""Numerical solvers for the objectives in PR2020 Eqs. (2), (3), (6).

No ridge/elastic-net penalty is added to Eq. (3).
"""
import warnings
import numpy as np
from scipy import ndimage as ndi
from sklearn.linear_model import lars_path

def soft(x,t):return np.sign(x)*np.maximum(np.abs(x)-t,0.)

def kkt_error(gram,cross,coef,lam):
    r=cross-gram@coef;active=np.abs(coef)>1e-9
    a=float(np.max(np.abs(r[active]-lam*np.sign(coef[active])))) if active.any() else 0.
    b=float(np.max(np.maximum(np.abs(r[~active])-lam,0))) if (~active).any() else 0.
    return max(a,b)

def sparse_family(design,target,lambdas,tol=1e-3,max_iter=6000):
    """Solve .5||target-design*a||² + lambda*||a||1 for all lambda.

    The design is a lossless small-coordinate representation of the global
    image dictionary. LARS path interpolation is exact between its knots;
    a checked FISTA polish handles dependent atoms and numerical degeneracy.
    """
    x=np.asfortranarray(design,dtype=np.float64);y=np.asarray(target,np.float64)
    gram=x.T@x;cross=x.T@y;n=len(y);k=x.shape[1];lam=np.asarray(lambdas,float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite regression input')
    notes=[]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            alphas,_,path=lars_path(x,y,Gram=gram,Xy=cross,method='lasso',alpha_min=float(lam.min()/n),max_iter=max(1000,k*4),eps=1e-10)
        notes=[str(w.message) for w in caught]
        knots=np.asarray(alphas)*n
        coef=np.stack([np.interp(lam,knots[::-1],row[::-1]) for row in path])
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
        coef=np.zeros((k,len(lam)));notes.append('LARS fallback: '+str(exc))
    lip=max(float(np.linalg.eigvalsh(gram)[-1]),1e-12);reports=[]
    for j,penalty in enumerate(lam):
        a=coef[:,j].copy();err=kkt_error(gram,cross,a,penalty);steps=0
        if err>tol:
            z=a.copy();t=1.
            def objective(c):return .5*float(c@(gram@c))-float(cross@c)+penalty*np.abs(c).sum()
            previous=objective(a)
            for step in range(1,max_iter+1):
                new=soft(z-(gram@z-cross)/lip,penalty/lip);value=objective(new)
                if value>previous+1e-7:
                    z=a.copy();t=1.;new=soft(z-(gram@z-cross)/lip,penalty/lip);value=objective(new)
                tn=(1+np.sqrt(1+4*t*t))/2;z=new+(t-1)/tn*(new-a);a=new;t=tn;previous=value
                if step%25==0:
                    err=kkt_error(gram,cross,a,penalty)
                    if err<=tol:steps=step;break
            else:steps=max_iter
            err=kkt_error(gram,cross,a,penalty);coef[:,j]=a
        reports.append(dict(lambda_value=float(penalty),kkt_error=float(err),converged=bool(err<=tol),polish_iterations=steps,active_atoms=int((np.abs(a)>1e-8).sum())))
    return coef,dict(solutions=reports,lars_warnings=notes)

def svt_tall(matrix,threshold):
    """Singular-value shrinkage using the small right Gram matrix."""
    gram=matrix.T@matrix;eig,v=np.linalg.eigh(gram);s=np.sqrt(np.maximum(eig,0));keep=s>threshold
    if not keep.any():return np.zeros_like(matrix),0
    vv=v[:,keep];factor=1-threshold/s[keep]
    return ((matrix@vv)*factor)@vv.T,int(keep.sum())

def robust_pca(matrix,alpha=None,tol=1e-5,max_iter=150):
    """Nuclear-norm RPCA relaxation of Eq. (6), solved by inexact ALM."""
    m=np.asarray(matrix,np.float64);shape=m.shape
    if m.ndim!=2 or min(shape)<1 or not np.isfinite(m).all():raise ValueError('Invalid RPCA matrix')
    alpha=float(alpha) if alpha is not None else 1/np.sqrt(max(shape))
    norm=float(np.linalg.norm(m));spectral=np.sqrt(max(0,float(np.linalg.eigvalsh(m.T@m)[-1])))
    if norm<1e-12:return m.copy(),np.zeros_like(m),dict(iterations=0,converged=True,relative_error=0.,rank=0,alpha=alpha)
    dual=max(spectral,float(np.abs(m).max())/alpha,1e-12);y=m/dual
    low=np.zeros_like(m);sparse=np.zeros_like(m);mu=1.25/max(spectral,1e-12);maximum=mu*1e7
    error=float('inf');rank=0
    for iteration in range(1,max_iter+1):
        low,rank=svt_tall(m-sparse+y/mu,1/mu)
        sparse=soft(m-low+y/mu,alpha/mu)
        residual=m-low-sparse;error=float(np.linalg.norm(residual)/norm)
        if error<tol:break
        y+=mu*residual;mu=min(maximum,mu*1.5)
    return low,sparse,dict(iterations=iteration,converged=bool(error<tol),relative_error=error,rank=rank,alpha=alpha)

def _gradient(u):
    gx=np.zeros_like(u);gy=np.zeros_like(u);gx[:,:-1]=u[:,1:]-u[:,:-1];gy[:-1]=u[1:]-u[:-1]
    return gx,gy

def _divergence(px,py):
    div=px.copy();div[:,1:]-=px[:,:-1];div+=py;div[1:]-=py[:-1];return div

def tv_inpaint(image,holes,max_iter=5000,tol=1e-5):
    """Wen--Chan--Yip ref.[34] predictor/corrector, pixel-hole specialization.

    Uses their Eqs.(14)-(16), with W=I because the missing values supplied
    by Chen Sec.4.2 are pixels, not missing wavelet coefficients. Known
    pixels use the hard-fidelity limit of Eq.(15). This specialization and
    all solver settings are explicit; no undisclosed wavelet basis is
    invented. tau=4, s=1/8, lambda=1 satisfy 16*s*lambda^2 < tau.
    """
    src=np.asarray(image,np.float64);holes=np.asarray(holes,bool)
    if not holes.any():return src.copy(),dict(iterations=0,converged=True,delta=0.)
    if holes.all():raise ValueError('TV filling needs known surrounding pixels')
    labels,n=ndi.label(holes,np.ones((3,3)))
    if n>1:
        # With known pixels fixed, disjoint 8-connected hole components
        # minimize independently. Local crops avoid iterating a whole
        # retinal canvas for a handful of missing pixels.
        out=src.copy();reports=[]
        for label,sl in enumerate(ndi.find_objects(labels),1):
            if sl is None:continue
            box=tuple(slice(max(0,s.start-3),min(src.shape[i],s.stop+3)) for i,s in enumerate(sl))
            h=labels[box]==label;filled,report=tv_inpaint(src[box],h,max_iter,tol)
            patch=out[box];patch[h]=filled[h];reports.append(report)
        return out,dict(iterations=max(r['iterations'] for r in reports),converged=all(r['converged'] for r in reports),
            delta=max(r['delta'] for r in reports),components=n,solver='Wen ref34 Eqs14-16, W=I pixel-hole and hard-fidelity specialization',tau=4.,dual_step=.125)
    yy,xx=np.where(holes);box=(slice(max(0,yy.min()-3),min(src.shape[0],yy.max()+4)),slice(max(0,xx.min()-3),min(src.shape[1],xx.max()+4)))
    h=holes[box];g=src[box]/255.;_,indices=ndi.distance_transform_edt(h,return_indices=True)
    u=g.copy();u[h]=g[tuple(indices[:,h])];px=np.zeros_like(u);py=np.zeros_like(u);delta=0.
    def project(x,y):
        scale=np.maximum(1.,np.sqrt(x*x+y*y));return x/scale,y/scale
    for iteration in range(1,max_iter+1):
        gx,gy=_gradient(u);hx,hy=project(px-.125*gx,py-.125*gy)
        new=np.clip(u-.25*_divergence(hx,hy),0,1);new[~h]=g[~h]
        gx,gy=_gradient(new);px,py=project(px-.125*gx,py-.125*gy)
        delta=float(np.max(np.abs(new[h]-u[h])));u=new
        if iteration>=20 and delta<tol:break
    out=src.copy();patch=out[box];patch[h]=u[h]*255
    return out,dict(iterations=iteration,converged=bool(delta<tol),delta=delta,solver='Wen ref34 Eqs14-16, W=I pixel-hole and hard-fidelity specialization',tau=4.,dual_step=.125)
