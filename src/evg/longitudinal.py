"""Concentrated Gaussian random-intercept likelihood for longitudinal relaxation kinetics."""
from __future__ import annotations

from collections import OrderedDict
import numpy as np
from scipy import linalg, optimize


class FamilyLikelihood:
    """Concentrated Gaussian family random-intercept likelihood with cohort-specific residual scales.

    Supports both exponential relaxation kinetics ``E[y|x,t] = beta_0 * x * exp(-lambda * t)``
    and linear interaction models ``E[y|x,t] = alpha_0 * x + beta_1 * (x * t)``, with exact
    ML or REML objective evaluation. Group and cohort identifiers can be arbitrary integers
    or strings and are automatically encoded into contiguous indices.
    """

    def __init__(self, Z, y, x, age, groups, cohort, counts=None, specific=False, linear=False):
        self.y = np.asarray(y, float)
        self.x = np.asarray(x, float)
        self.age = np.asarray(age, float)

        unique_groups, g_inv = np.unique(np.asarray(groups), return_inverse=True)
        unique_cohorts, c_inv = np.unique(np.asarray(cohort), return_inverse=True)
        self.group_labels = unique_groups
        self.cohort_labels = unique_cohorts
        self.g = g_inv
        self.c = c_inv
        self.n_cohorts = len(unique_cohorts)

        G = len(unique_groups)
        self.counts = np.ones(G) if counts is None else np.asarray(counts, float)
        if len(self.counts) != G:
            raise ValueError(f"counts length ({len(self.counts)}) must match number of unique groups ({G}).")
        self.ng = np.bincount(self.g, minlength=G)
        self.gc = np.array([self.c[np.flatnonzero(self.g == g)[0]] for g in range(G)])
        rc = self.counts[self.g]
        active = rc > 0
        Z = np.asarray(Z, float)
        if Z.ndim == 1:
            Z = Z[:, None]
        sc = Z[active].std(axis=0)
        sc[sc < 1e-8] = 1
        _, r, piv = linalg.qr(Z[active] / sc, mode="economic", pivoting=True)
        rank = np.linalg.matrix_rank(r)
        self.Z = Z[:, sorted(piv[:rank])]
        self.Z = self.Z / np.maximum(np.sqrt(np.mean(self.Z[active] ** 2, axis=0)), 1e-8)
        self.specific = specific
        self.linear = linear
        self.G = G
        self.H = np.eye(G)[self.g].T
        self.SZ = self.H @ self.Z
        self.SY = self.H @ self.y
        self.ZZ = np.stack([self.Z[self.g == g].T @ self.Z[self.g == g] for g in range(G)])
        self.ZY = np.stack([self.Z[self.g == g].T @ self.y[self.g == g] for g in range(G)])
        self.YY = self.H @ (self.y * self.y)
        self.N = int(self.counts @ self.ng)
        self.cache = OrderedDict()

    def suff(self, lam):
        key = float(lam)
        if key in self.cache:
            return self.cache[key]
        e = self.x if self.linear else self.x * np.exp(-lam * self.age)
        if self.specific and self.n_cohorts > 1:
            extra = [e * (self.c == k) for k in range(self.n_cohorts)]
        else:
            extra = [e]
        if self.linear:
            extra.append(self.x * self.age)
        E = np.column_stack(extra)
        p0 = self.Z.shape[1]
        p = p0 + E.shape[1]
        XX = np.zeros((self.G, p, p))
        XY = np.zeros((self.G, p))
        SX = np.column_stack([self.SZ, self.H @ E])
        XX[:, :p0, :p0] = self.ZZ
        XY[:, :p0] = self.ZY
        XY[:, p0:] = self.H @ (E * self.y[:, None])
        for j in range(E.shape[1]):
            v = self.H @ (self.Z * E[:, j, None])
            XX[:, :p0, p0 + j] = v
            XX[:, p0 + j, :p0] = v
            for k in range(E.shape[1]):
                XX[:, p0 + j, p0 + k] = self.H @ (E[:, j] * E[:, k])
        self.cache[key] = (XX, XY, SX, p)
        if len(self.cache) > 5:
            self.cache.popitem(last=False)
        return self.cache[key]

    def evaluate(self, params, reml=False, details=False, fixed_lambda=None, zero_rho=False):
        delta = params[0]
        rho = 0.0 if zero_rho else np.exp(params[1])
        lam = 0.0 if self.linear else (fixed_lambda if fixed_lambda is not None else params[-1])
        XX, XY, SX, p = self.suff(lam)
        hc = np.exp(delta * self.gc)
        w = self.counts / hc
        f = self.counts * rho / (hc * (hc + self.ng * rho))
        A = np.einsum("g,gij->ij", w, XX) - np.einsum("g,gi,gj->ij", f, SX, SX)
        q = w @ XY - np.einsum("g,gi,g->i", f, SX, self.SY)
        yy = w @ self.YY - np.sum(f * self.SY ** 2)
        try:
            ch = linalg.cho_factor(A, lower=True, check_finite=False)
            b = linalg.cho_solve(ch, q, check_finite=False)
            rss = float(yy - b @ q)
            ld = float(np.sum(self.counts * ((self.ng - 1) * np.log(hc) + np.log(hc + self.ng * rho))))
            if rss <= 0 or self.N <= p:
                return 1e100
            df = self.N - p if reml else self.N
            logdet = 2 * np.log(np.diag(ch[0])).sum() if reml else 0.0
            obj = 0.5 * (ld + df * np.log(rss / df) + logdet)
            if details:
                V = rss / df * linalg.cho_solve(ch, np.eye(p), check_finite=False)
                return dict(
                    objective=obj,
                    loglik=-0.5 * (ld + self.N * (np.log(2 * np.pi * rss / self.N) + 1)),
                    coefficients=b,
                    vcov=V,
                    lambda_hat=float(lam),
                    delta=float(delta),
                    rho=float(rho),
                    sigma2=float(rss / df),
                    N=self.N,
                    p=p,
                )
            return obj
        except (ValueError, np.linalg.LinAlgError, OverflowError):
            return 1e100

    def fit(self, reml=False, start=None, fixed_lambda=None, multistart=False):
        israte = not self.linear and fixed_lambda is None
        starts = [np.array([0.0, -1.0] + ([0.32] if israte else []))] if start is None else [np.asarray(start, float)]
        if multistart and israte:
            starts += [np.array([starts[0][0], starts[0][1], x]) for x in [-0.2, 1.2, 4.0]]
        bounds = [(-10, 10), (-18, 12)] + ([(-4, 20)] if israte else [])
        fits = []
        for s in starts:
            if len(s) != len(bounds):
                s = np.r_[s[:2], 0.32] if israte else s[:2]
            opt = optimize.minimize(
                lambda t: self.evaluate(t, reml, fixed_lambda=fixed_lambda),
                s,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-11, "gtol": 1e-5, "maxiter": 180, "maxls": 30},
            )
            fits.append((opt.fun, opt.x, False, opt.success))
        best = min(fits, key=lambda x: x[0])
        converged_near_best = [v for v in fits if v[3] and v[0] <= best[0] + 1e-7]
        if converged_near_best:
            best = min(converged_near_best, key=lambda x: x[0])
        if best[1][1] < -8 or multistart:
            s = np.r_[best[1][0], best[1][-1]] if israte else np.array([best[1][0]])
            ob = optimize.minimize(
                lambda t: self.evaluate(t, reml, fixed_lambda=fixed_lambda, zero_rho=True),
                s,
                method="L-BFGS-B",
                bounds=[(-10, 10)] + ([(-4, 20)] if israte else []),
                options={"ftol": 1e-11, "gtol": 1e-5, "maxiter": 180},
            )
            if ob.fun < best[0]:
                best = (ob.fun, ob.x, True, ob.success)
        result = self.evaluate(best[1], reml, True, fixed_lambda, best[2])
        if not isinstance(result, dict):
            raise ValueError("No finite estimable likelihood")
        result.update(
            converged=bool(best[3]),
            parameters=np.array(
                [result["delta"], np.log(max(result["rho"], 1e-8))] + ([result["lambda_hat"]] if israte else [])
            ),
            half_life=np.log(2) / result["lambda_hat"] if result["lambda_hat"] > 0 and not self.linear else np.inf,
            boundary=bool(israte and (result["lambda_hat"] < -3.999 or result["lambda_hat"] > 19.999)),
        )
        return result
