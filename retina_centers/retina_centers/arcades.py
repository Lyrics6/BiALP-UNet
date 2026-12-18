"""Paired vascular-arcade geometry for foveal search orientation."""
from __future__ import annotations

import numpy as np


def _weighted_fit(x, y, weight, degree):
    design=np.stack([x**p for p in range(degree+1)],axis=1)
    robust=weight.copy()
    for _ in range(4):
        root=np.sqrt(np.maximum(robust,1e-8))
        coeff=np.linalg.lstsq(design*root[:,None],y*root,rcond=None)[0]
        residual=y-design@coeff
        scale=max(.025,float(np.median(np.abs(residual)))*1.4826)
        robust=weight*np.minimum(1,1.5*scale/(np.abs(residual)+1e-6))
    return coeff,residual


def estimate_arcades(strength, od_center, radius, side):
    """Fit upper/lower branches in coordinates reflected toward the temporal side.

    The axis is inferred from branch midpoints. It is a geometric hypothesis,
    not a direct observation of the fovea, and is rejected when support is weak.
    Returned points and coefficients use working-image coordinates or units of R.
    """
    radius=float(radius);ox,oy=map(float,od_center)
    ys,xs=np.nonzero(strength > .20)
    weights=strength[ys,xs].astype(float)
    u=side*(xs-ox)/radius
    v=(ys-oy)/radius
    branches=[[],[]]
    for center in np.arange(.24,1.25,.10):
        column=(np.abs(u-center)<.055)
        for branch,sign in enumerate([-1,1]):
            take=column & (sign*v>.15) & (sign*v<.90)
            if take.sum()<6:continue
            values=v[take];ww=weights[take]
            # Pick the strongest continuous ridge in this column, then average
            # the close artery/vein pair rather than isolated high responses.
            centers=np.arange(-.90,.91,.025)
            mass=np.array([ww[np.abs(values-c)<.055].sum() for c in centers])
            peak=centers[int(np.argmax(mass))]
            ridge=np.abs(values-peak)<.07
            if ww[ridge].sum()<2:continue
            y=float(np.average(values[ridge],weights=ww[ridge]))
            branches[branch].append([float(center),y,float(ww[ridge].sum())])
    result=dict(accepted=False,confidence=0.,reason='insufficient_paired_arcades',
                angle_degrees=0.,axis_offset=0.,upper_points=branches[0],lower_points=branches[1])
    if min(map(len,branches))<5:return result
    upper=np.asarray(branches[0]);lower=np.asarray(branches[1])
    # The upper and lower branch must both extend well toward the macular side.
    if min(upper[:,0].max()-upper[:,0].min(),lower[:,0].max()-lower[:,0].min())<.50:return result
    cu,ru=_weighted_fit(upper[:,0],upper[:,1],np.sqrt(upper[:,2]),2)
    cl,rl=_weighted_fit(lower[:,0],lower[:,1],np.sqrt(lower[:,2]),2)
    paired=sorted(set(np.round(upper[:,0],3)) & set(np.round(lower[:,0],3)))
    if len(paired)<5:return result
    midpoint=[]
    for x in paired:
        a=upper[np.argmin(np.abs(upper[:,0]-x))]
        b=lower[np.argmin(np.abs(lower[:,0]-x))]
        midpoint.append([x,(a[1]+b[1])/2,np.sqrt(a[2]*b[2])])
    midpoint=np.asarray(midpoint)
    # A freely extrapolated midpoint line can mistake arcade asymmetry for head
    # tilt. Anchor its axis at the local vessel origin close to the optic disc.
    root=(np.abs(u)<.17)&(np.abs(v)<.17)
    if weights[root].sum()>=3:
        root_u=float(np.average(u[root],weights=weights[root]))
        root_v=float(np.average(v[root],weights=weights[root]))
    else:
        root_u,root_v=0.,0.
    ax=midpoint[:,0]-root_u;ay=midpoint[:,1]-root_v
    ww=np.sqrt(midpoint[:,2]);robust=ww.copy()
    for _ in range(4):
        slope=float(np.sum(robust*ax*ay)/max(np.sum(robust*ax*ax),1e-6))
        residual=ay-slope*ax
        scale=max(.025,float(np.median(np.abs(residual)))*1.4826)
        robust=ww*np.minimum(1,1.5*scale/(np.abs(residual)+1e-6))
    axis=np.array([root_v-slope*root_u,slope])
    angle=float(np.degrees(np.arctan(axis[1])))
    fit_error=float(np.sqrt(np.mean(np.r_[ru,rl]**2)))
    axis_error=float(np.sqrt(np.mean(residual**2)))
    width=np.polynomial.polynomial.polyval(.9,cl)-np.polynomial.polynomial.polyval(.9,cu)
    confidence=float(np.clip((len(paired)-3)/6,0,1)*np.exp(-.5*(fit_error/.09)**2)*np.exp(-.5*(axis_error/.06)**2))
    accepted=bool(abs(angle)<=25 and fit_error<.14 and axis_error<.10 and .35<width<1.65 and confidence>.25)
    result.update(accepted=accepted,confidence=confidence,
                  reason='paired_arcades' if accepted else 'unstable_arcade_geometry',
                  angle_degrees=angle,axis_offset=float(axis[0]),
                  upper_coefficients=cu.tolist(),lower_coefficients=cl.tolist(),
                  axis_coefficients=axis.tolist(),fit_error=fit_error,axis_error=axis_error,
                  width_at_fovea=float(width),paired_bins=len(paired),
                  vessel_origin=[root_u,root_v])
    return result
