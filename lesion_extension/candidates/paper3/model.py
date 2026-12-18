"""Wang et al., TMI 2019, equations (6)--(15), with observed-entry masks.

Component zero ALWAYS denotes shared background noise, not the smallest variance.
This implementation uses a generalised EM step: one weighted ALS sweep.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp


def posterior(residual, mixing, variance):
    logp = (np.log(mixing)[None, None, :]
            - .5 * np.log(2 * np.pi * variance)[None, None, :]
            - .5 * residual[..., None] ** 2 / variance)
    norm = logsumexp(logp, axis=2)
    return np.exp(logp - norm[..., None]), norm


def update_noise(residual, observed, n_normal, gamma, floor):
    e1, e2 = residual[:, :n_normal], residual[:, n_normal:]
    m1, m2 = observed[:, :n_normal], observed[:, n_normal:]
    g = gamma * m2[..., None]
    nk = g.sum(axis=(0, 1))
    mixing = np.maximum(nk, 1e-12)
    mixing /= mixing.sum()
    numer = (g * e2[..., None] ** 2).sum(axis=(0, 1))
    variance = numer / np.maximum(nk, 1e-12)
    variance[0] = (numer[0] + (e1[m1] ** 2).sum()) / (nk[0] + m1.sum())
    return mixing, np.maximum(variance, floor)


def _solve(gram, rhs):
    # Tiny diagonal jitter only protects a singular numerical system.
    eye = np.eye(gram.shape[-1])
    scale = np.maximum(np.trace(gram, axis1=-2, axis2=-1), 1e-12)
    return np.linalg.solve(gram + (1e-10 * scale)[..., None, None] * eye,
                           rhs[..., None])[..., 0]


def weighted_als(x, precision, u, v):
    """Minimise sum precision*(X-U V.T)^2, not precision^2 times error."""
    u, v = u.copy(), v.copy()
    for j in range(x.shape[1]):
        w = precision[:, j]
        v[j] = _solve(u.T @ (w[:, None] * u), u.T @ (w * x[:, j]))
    outer = (v[:, :, None] * v[:, None, :]).reshape(len(v), -1)
    for start in range(0, len(u), 2048):
        stop = min(start + 2048, len(u)); w = precision[start:stop]
        gram = (w @ outer).reshape(-1, v.shape[1], v.shape[1])
        rhs = (w * x[start:stop]) @ v
        u[start:stop] = _solve(gram, rhs)
    # Remove irrelevant factor scaling, preserving the product.
    q, rr = np.linalg.qr(v)
    return u @ rr.T, q


@dataclass
class SharedNoiseLRMF:
    rank: int = 6
    components: int = 4
    max_iter: int = 100
    tol: float = 1e-4  # absolute TOTAL negative log likelihood, per paper
    seed: int = 20261211
    variance_floor: float = 1e-6  # intensities scaled to [0,1]

    def fit(self, x, n_normal, observed=None):
        x = np.asarray(x, dtype=np.float64)
        observed = np.ones(x.shape, bool) if observed is None else np.asarray(observed, bool)
        if x.ndim != 2 or observed.shape != x.shape or not np.isfinite(x[observed]).all():
            raise ValueError('Expected finite observed pixels in a d by n matrix')
        if not (0 < n_normal < x.shape[1]) or not (0 < self.rank < min(x.shape)):
            raise ValueError('Need normal and abnormal columns and rank < min(d,n)')
        if self.components < 2 or not observed[:, :n_normal].any() or not observed[:, n_normal:].any():
            raise ValueError('Need observations in both groups and >=2 components')
        self.n_normal_ = n_normal
        # SVD of normals + a seeded small perturbation. The paper does not specify
        # a random distribution; this pilot declares its more stable initialiser.
        mean = np.divide((np.where(observed[:, :n_normal], x[:, :n_normal], 0)).sum(1),
                         observed[:, :n_normal].sum(1), out=np.zeros(len(x)),
                         where=observed[:, :n_normal].sum(1) > 0)
        clean = np.where(observed, x, mean[:, None])
        rng = np.random.default_rng(self.seed)
        init = clean[:, :n_normal]
        left, singular, _ = np.linalg.svd(init, full_matrices=False)
        if self.rank > left.shape[1]:
            raise ValueError('SVD normal initialisation requires rank <= n_normal')
        u = left[:, :self.rank] * np.sqrt(singular[:self.rank])
        u += rng.normal(0, 1e-3, u.shape)
        v = np.linalg.lstsq(u, clean, rcond=None)[0].T
        residual = clean - u @ v.T
        base = max(float(np.mean(residual[:, :n_normal][observed[:, :n_normal]] ** 2)), self.variance_floor)
        variance = np.maximum(base * np.geomspace(1, 25, self.components)
                              * np.r_[1., rng.uniform(.9, 1.1, self.components - 1)], self.variance_floor)
        mixing = np.r_[.8, np.full(self.components-1, .2/(self.components-1))]

        def nll(uu, vv, pi, var):
            e = clean - uu @ vv.T
            normal = .5 * (np.log(2*np.pi*var[0]) + e[:, :n_normal] ** 2 / var[0])
            _, logden = posterior(e[:, n_normal:], pi, var)
            return float(normal[observed[:, :n_normal]].sum() - logden[observed[:, n_normal:]].sum())

        previous = nll(u, v, mixing, variance)
        self.history_ = [dict(iteration=0, nll=previous, nll_per_observation=previous/observed.sum())]
        self.converged_ = False
        for iteration in range(1, self.max_iter+1):
            residual = clean - u @ v.T
            gamma, _ = posterior(residual[:, n_normal:], mixing, variance)
            pi_new, var_new = update_noise(residual, observed, n_normal, gamma, self.variance_floor)
            precision = np.empty_like(clean)
            precision[:, :n_normal] = 1 / var_new[0]
            precision[:, n_normal:] = np.sum(gamma / var_new, axis=2)
            precision *= observed
            un, vn = weighted_als(clean, precision, u, v)
            current = nll(un, vn, pi_new, var_new)
            # Reject any appreciable objective increase instead of concealing it.
            if current > previous + 1e-6 * max(1, abs(previous)):
                raise ArithmeticError(f'GEM objective increased: {previous} -> {current}')
            change = previous - current
            u, v, mixing, variance = un, vn, pi_new, var_new
            self.history_.append(dict(iteration=iteration, nll=current,
                                     nll_per_observation=current/observed.sum(), improvement=change))
            if iteration % 10 == 0:
                print(f'EM {iteration:3}: NLL/observed={current/observed.sum():.6f}; delta={change:.6g}', flush=True)
            if abs(change) < self.tol:
                self.converged_ = True
                break
            previous = current
        self.u_, self.v_, self.mixing_, self.variance_ = u, v, mixing, variance
        self.observed_ = observed.copy()
        return self

    def maps(self, x, v, observed):
        background = self.u_ @ v.T
        residual = np.asarray(x) - background
        gamma, _ = posterior(residual, self.mixing_, self.variance_)
        # Eq.(15): only strictly dominating shared-noise responsibility is removed.
        keep = ~np.all(gamma[:, :, :1] > gamma[:, :, 1:], axis=2) & observed
        lesion = np.where(keep, np.abs(residual), 0)
        return dict(background=background, residual=np.where(observed, np.abs(residual), 0),
                    lesion=lesion, noise_probability=np.where(observed, gamma[:, :, 0], 0))

    def query(self, x, observed=None, max_iter=50):
        """Paper V.F: freeze U, pi and variances; update query coefficients only."""
        x = np.asarray(x, float)
        if x.ndim == 1: x = x[:, None]
        observed = np.ones(x.shape, bool) if observed is None else np.asarray(observed, bool)
        clean = np.where(observed, x, 0)
        u = self.u_
        v = np.zeros((x.shape[1], self.rank))
        for j in range(x.shape[1]):
            w = observed[:, j].astype(float)
            v[j] = _solve(u.T @ (w[:, None]*u), u.T @ (w*clean[:, j]))
        for _ in range(max_iter):
            old = v.copy()
            gamma, _ = posterior(clean-u@v.T, self.mixing_, self.variance_)
            precision = (gamma/self.variance_).sum(2)*observed
            for j in range(x.shape[1]):
                w = precision[:, j]
                v[j] = _solve(u.T @ (w[:, None]*u), u.T @ (w*clean[:, j]))
            if np.linalg.norm(v-old) <= 1e-7 * max(1, np.linalg.norm(old)): break
        return self.maps(clean, v, observed), v

    def save(self, path):
        np.savez_compressed(path, u=self.u_, v=self.v_, mixing=self.mixing_, variance=self.variance_,
                            rank=self.rank, components=self.components, n_normal=self.n_normal_)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            obj = cls(rank=int(f['rank']), components=int(f['components']))
            obj.u_, obj.v_, obj.mixing_, obj.variance_ = (f[k].copy() for k in ['u','v','mixing','variance'])
            obj.n_normal_ = int(f['n_normal'])
        return obj
