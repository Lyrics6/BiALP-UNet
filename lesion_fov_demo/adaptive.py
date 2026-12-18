"""Pilot for normal-background reconstruction on the observed aligned field.
Run this file to fit the small patch basis and check the DDR development images.
The input is the aligned vessel-filled RGB image and its actual field mask.
"""
from pathlib import Path
import sys
import json
import numpy as np
from scipy import ndimage as ndi
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'lesion_extension'))
from methods import MODELS, data, digest, read, normal_api

P = 24
CORE = 8
R = (P - CORE) // 2
SEED = 20261213


def normal_patches():
    fit = read(MODELS / 'normal_pca/fit.json')
    rows = [r for r in read(ROOT / 'lesion_extension/active_manifest_v2.json')['rows']
            if r['role'] == 'normal_fit']
    assert [r['image_id'] for r in rows] == fit['training_ids'] and len(rows) == 124
    rng = np.random.default_rng(SEED)
    patches = []
    for r in rows:
        d = data(r, ('filled', 'fov'))
        # Mix interior and near-edge patches while keeping all training pixels valid.
        mask = d['fov']
        full = ndi.minimum_filter(mask, size=P, mode='constant', cval=0)
        y, x = np.nonzero(full)
        edge = np.flatnonzero(ndi.distance_transform_edt(full)[y, x] < P)
        ids = np.r_[rng.choice(len(y), 64, replace=False), rng.choice(edge, 32, replace=False)]
        for i in ids:
            box = np.s_[y[i]-P//2:y[i]+P//2, x[i]-P//2:x[i]+P//2]
            assert mask[box].all()
            patches.append(d['filled'][box].ravel())
    x = np.asarray(patches, np.float32)
    model = PCA(n_components=12, svd_solver='randomized', random_state=SEED).fit(x)
    np.savez_compressed(HERE / 'patch_basis.npz', mean=model.mean_, basis=model.components_,
                        training_ids=fit['training_ids'], patch_samples=len(x))
    print('Normal images', len(rows), 'patch samples', len(x), flush=True)


class Adaptive:
    def __init__(self):
        path = MODELS / 'normal_pca/model.npz'
        assert digest(path) == read(path.with_name('fit.json'))['model_sha256']
        self.global_model = normal_api.NormalBackgroundPCA.load(path)
        with np.load(HERE / 'patch_basis.npz', allow_pickle=False) as z:
            self.mean, self.basis = z['mean'], z['basis']
        self.blend = np.clip(ndi.distance_transform_edt(self.global_model.support) / 12, 0, 1).astype(np.float32)

    def peripheral(self, rgb, fov, needed):
        # Predict a central 8x8 block only from its visible 24x24 surroundings.
        # Positive overlap weights avoid seams at tile boundaries.
        h, w = fov.shape
        rgb_pad = np.pad(rgb, ((R,P),(R,P),(0,0)))
        fov_pad = np.pad(fov, ((R,P),(R,P)))
        sums = np.zeros((h+CORE,w+CORE,3), np.float32)
        weights = np.zeros(sums.shape[:2], np.float32)
        context = np.zeros_like(weights)
        win = np.hanning(CORE+2)[1:-1].astype(np.float32)
        window = np.outer(win, win)
        step = CORE//2
        y,x = np.where(needed)
        if y.size:
            tiles = np.unique((y//step)*(w+1) + x//step)
            ys, xs = np.divmod(tiles, w+1)
            starts = {(max(0,int(j)*step-dy),max(0,int(i)*step-dx))
                      for j,i in zip(ys,xs) for dy in (0,step) for dx in (0,step)}
            mid = np.zeros((P,P),bool)
            mid[R:R+CORE,R:R+CORE] = True
            center = np.repeat(mid.ravel(), 3)
            u_center = self.basis[:,center].copy()
            mu_center = self.mean[center]
            prior = np.eye(len(self.basis),dtype=np.float32)*0.015
            for y0,x0 in sorted(starts):
                box = np.s_[y0:y0+P,x0:x0+P]
                observed = fov_pad[box] & ~mid
                valid = np.repeat(observed.ravel(),3)
                u = self.basis[:,valid]
                v = rgb_pad[box].ravel()[valid] - self.mean[valid]
                # With no visible context the solution is the normal-patch mean.
                coeff = np.linalg.solve(u@u.T+prior, u@v)
                estimate = (mu_center + coeff@u_center).reshape(CORE,CORE,3)
                dst = np.s_[y0:y0+CORE,x0:x0+CORE]
                sums[dst] += window[:,:,None] * estimate
                weights[dst] += window
                context[dst] += window * observed.sum() / (P*P-CORE*CORE)
        covered = weights[:h,:w] > 0
        denom = np.maximum(weights, 1e-8)
        return (sums/denom[:,:,None])[:h,:w], (context/denom)[:h,:w], covered

    def reconstruct(self, rgb, fov):
        fov = np.asarray(fov,bool)
        # Do not use the global adapter's pass-through outside its learned area.
        bg, _, usable = self.global_model.reconstruct(rgb, fov)
        weight = self.blend * usable
        local, context, covered = self.peripheral(rgb, fov, fov & (weight < 1))
        out = np.zeros(rgb.shape, np.float32)
        out[usable] = bg[usable].astype(np.float32) * weight[usable,None]
        out[fov] += local[fov] * (1-weight[fov,None])
        valid = fov & ((usable & (weight==1)) | (covered & (context>0)))
        out = np.clip(out,0,255)
        residual = np.sqrt(np.mean((rgb.astype(np.float32)-out)**2,axis=2))
        residual[~valid] = np.nan
        return dict(background=np.rint(out).astype(np.uint8), residual=residual,
                    valid=valid, wide=usable, local_only=fov & ~usable,
                    local_context=context, global_weight=weight)


def main():
    normal_patches()
    model = Adaptive()
    with np.load(MODELS / 'source_pca96/model.npz',allow_pickle=False) as z:
        common = z['roi']
    with np.load(MODELS / 'paper4/model.npz',allow_pickle=False) as z:
        assert np.array_equal(common, z['roi'])
    rows = [r for r in read(ROOT/'lesion_region_fusion_20261213/protocol.json')['rows']
            if r['role']=='lesion_dev']
    assert len(rows)==80
    records = []
    files = HERE / 'examples'
    files.mkdir(exist_ok=True)
    worst = 2.
    for i, row in enumerate(rows,1):
        d = data(row, ('filled','fov'))
        rgb, fov = d['filled'], d['fov']
        result = model.reconstruct(rgb, fov)
        assert np.array_equal(np.isfinite(result['residual']), result['valid'])
        assert not result['valid'][~fov].any()
        frac = lambda m: float(np.mean(m[fov]))
        rec = dict(id=row['image_id'], fov_pixels=int(fov.sum()), common=frac(common),
                   wide=frac(result['wide']), adaptive=frac(result['valid']),
                   no_context=int((fov & ~result['valid']).sum()),
                   thin_context=int((result['local_only'] & (result['local_context'] < .25)).sum()))
        records.append(rec)
        if rec['wide'] < worst:
            worst = rec['wide']
            np.savez_compressed(files/'least_covered.npz', image_id=row['image_id'],
                                rgb=rgb, fov=fov, common=fov&common, **result)
        if i%10==0:
            print('DDR development',i,'of',len(rows),flush=True)
    stats = {k:dict(mean=float(np.mean([r[k] for r in records])),
                    minimum=min(r[k] for r in records)) for k in ('common','wide','adaptive')}
    summary = dict(measure='Per-image fraction of aligned valid field with background support',
                   images=len(records), coverage=stats,
                   unestimated_pixels=sum(r['no_context'] for r in records),
                   thin_context_pixels=sum(r['thin_context'] for r in records),
                   scope='Coverage only. No lesion labels, detection thresholds or holdout evaluation.',
                   rows=records)
    (HERE/'coverage.json').write_text(json.dumps(summary,indent=2), encoding='utf8')
    print(stats, summary['unestimated_pixels'],summary['thin_context_pixels'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
