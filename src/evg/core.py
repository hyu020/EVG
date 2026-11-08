"""Core Exposure-Visibility Geometry (EVG) estimators and subspace equivalence bounds."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy import linalg, optimize, stats


@dataclass
class Piece:
    """One statistically independent block of samples (a cohort or family-disjoint split).

    Attributes
    ----------
    name : str
        Identifier of the cohort or split.
    Br : np.ndarray
        (n x P) covariate-residualised methylation matrix.
    xr : np.ndarray
        (n,) covariate-residualised exposure vector.
    dof : int
        Residual degrees of freedom (n - rank(Z) - 1).
    clusters : Optional[np.ndarray]
        Optional (n,) array of family or cluster identifiers aligned with rows of Br.
    sample_ids : Optional[np.ndarray]
        Optional (n,) array of sample identifiers aligned with rows of Br.
    meta : dict
        Metadata dictionary recording sample filtering and covariate retention.
    """
    name: str
    Br: np.ndarray
    xr: np.ndarray
    dof: int
    clusters: Optional[np.ndarray] = None
    sample_ids: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.xr)

    @property
    def p(self) -> int:
        return int(self.Br.shape[1])

    def delta(self, cols=slice(None)) -> np.ndarray:
        return (self.Br[:, cols].T @ self.xr) / float(self.xr @ self.xr)

    def weight(self) -> float:
        """Inverse-noise weight proportional to residual exposure sum of squares (x'x)."""
        return float(self.xr @ self.xr)


def make_piece(
    name: str,
    B: np.ndarray,
    x: np.ndarray,
    Z: Optional[np.ndarray] = None,
    clusters: Optional[Sequence] = None,
    sample_ids: Optional[Sequence] = None,
    dtype=np.float64,
    meta: Optional[dict] = None,
    svd_tol: float = 1e-8,
    max_col_na_frac: float = 0.20,
    missing_policy: str = "drop_rows",
    drop_unobserved_probes: bool = False,
) -> Piece:
    """Residualise methylation B (n x P) and exposure x on covariates Z using rank-revealing SVD.

    Parameters
    ----------
    name : str
        Cohort or split identifier.
    B : np.ndarray
        (n x P) methylation matrix (samples by probes).
    x : np.ndarray
        (n,) exposure vector.
    Z : Optional[np.ndarray]
        (n x q) covariate matrix. An intercept column is prepended automatically.
    clusters : Optional[Sequence]
        Optional (n,) family or cluster identifiers, filtered synchronously with B and x.
    sample_ids : Optional[Sequence]
        Optional (n,) sample identifiers, filtered synchronously with B and x.
    dtype : numpy dtype
        Storage dtype for residualised matrix Br (default: float64).
    meta : Optional[dict]
        Additional metadata to attach to the returned Piece.
    svd_tol : float
        Relative singular value threshold for rank determination.
    max_col_na_frac : float
        Maximum fraction of missing values permitted in a covariate column before that
        unmeasured column is excluded (default: 0.20).
    missing_policy : str
        How to handle rows with missing covariates among retained columns:
        ``"drop_rows"`` (default) filters to complete-case samples;
        ``"median_impute"`` imputes column medians;
        ``"error"`` raises a ValueError if any finite-check fails.
    """
    B = np.asarray(B, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if B.ndim != 2 or len(x) != B.shape[0]:
        raise ValueError(f"{name}: B must be (n x P) matching length of x ({len(x)}).")

    n_input = len(x)
    cl_arr = None if clusters is None else np.asarray(clusters)
    sid_arr = None if sample_ids is None else np.asarray(sample_ids)
    if cl_arr is not None and len(cl_arr) != n_input:
        raise ValueError(f"{name}: clusters length ({len(cl_arr)}) must match n ({n_input}).")
    if sid_arr is not None and len(sid_arr) != n_input:
        raise ValueError(f"{name}: sample_ids length ({len(sid_arr)}) must match n ({n_input}).")

    ok_x = np.isfinite(x)
    kept_cov_cols: List[int] = []
    dropped_cov_cols: List[int] = []

    if Z is None:
        ok = ok_x
        Z_clean = np.ones((int(ok.sum()), 1), dtype=np.float64)
    else:
        Z_raw = np.asarray(Z, dtype=np.float64)
        if Z_raw.ndim == 1:
            Z_raw = Z_raw[:, None]
        if Z_raw.shape[0] != n_input:
            raise ValueError(f"{name}: Z row count ({Z_raw.shape[0]}) must match n ({n_input}).")

        if missing_policy == "error":
            if not (ok_x.all() and np.isfinite(Z_raw).all()):
                raise ValueError(f"{name}: non-finite values found in exposure or covariates.")
            ok = ok_x
            kept_cov_cols = list(range(Z_raw.shape[1]))
            Z_clean = np.column_stack([np.ones(int(ok.sum())), Z_raw[ok]])
        elif missing_policy == "drop_rows":
            # Only drop covariate columns that are largely unmeasured in this piece (> max_col_na_frac missing)
            if ok_x.any() and Z_raw.shape[1] > 0:
                na_frac = 1.0 - np.isfinite(Z_raw[ok_x]).mean(axis=0)
                kept_cov_cols = [j for j in range(Z_raw.shape[1]) if na_frac[j] <= max_col_na_frac]
                dropped_cov_cols = [j for j in range(Z_raw.shape[1]) if na_frac[j] > max_col_na_frac]
            if kept_cov_cols:
                Z_sub = Z_raw[:, kept_cov_cols]
                ok = ok_x & np.isfinite(Z_sub).all(axis=1)
                Z_clean = np.column_stack([np.ones(int(ok.sum())), Z_sub[ok]])
            else:
                ok = ok_x
                Z_clean = np.ones((int(ok.sum()), 1), dtype=np.float64)
        elif missing_policy == "median_impute":
            ok = ok_x
            Z_sub = Z_raw[ok].copy()
            for j in range(Z_sub.shape[1]):
                col = Z_sub[:, j]
                fin = np.isfinite(col)
                if fin.any():
                    kept_cov_cols.append(j)
                    if not fin.all():
                        col[~fin] = float(np.median(col[fin]))
                else:
                    dropped_cov_cols.append(j)
            if kept_cov_cols:
                Z_clean = np.column_stack([np.ones(int(ok.sum())), Z_sub[:, kept_cov_cols]])
            else:
                Z_clean = np.ones((int(ok.sum()), 1), dtype=np.float64)
        else:
            raise ValueError(f"Unsupported missing_policy: {missing_policy}")

    B = B[ok]
    x = x[ok]
    if cl_arr is not None:
        cl_arr = cl_arr[ok]
    if sid_arr is not None:
        sid_arr = sid_arr[ok]

    if len(x) < 3:
        raise ValueError(f"{name}: fewer than 3 complete samples remaining after filtering.")

    if np.isinf(B).any():
        raise ValueError(f"{name}: B contains infinite values; missing measurements must be NaN.")
    obs_probe_mask = np.isfinite(B).any(axis=0)
    if not obs_probe_mask.all():
        if drop_unobserved_probes:
            B = B[:, obs_probe_mask]
            if B.shape[1] == 0:
                raise ValueError(f"{name}: no observed probes remain in B.")
        else:
            raise ValueError(
                f"{name}: an entirely unobserved probe has no estimable exposure effect. "
                "Pass drop_unobserved_probes=True, use bundle['B_observed'], or specify a reference-based reconstruction design."
            )
    n_imputed = int(np.isnan(B).sum())
    if np.isnan(B).any():
        mu = np.nanmean(B, axis=0)
        r, c = np.where(np.isnan(B))
        B[r, c] = mu[c]

    u_svd, s_svd, _ = linalg.svd(Z_clean, full_matrices=False)
    rank = int(np.sum(s_svd > svd_tol * max(s_svd[0], 1e-12))) if len(s_svd) else 0
    if len(x) - rank - 1 <= 0:
        raise ValueError(f"{name}: no residual degrees of freedom after adjustment and exposure fitting.")
    Q = u_svd[:, :rank]
    Br = B - Q @ (Q.T @ B)
    xr = x - Q @ (Q.T @ x)
    if xr @ xr < 1e-10:
        raise ValueError(f"{name}: exposure collinear with covariates")

    info_meta = dict(meta or {})
    info_meta.update(
        n_input=int(n_input),
        n_retained=int(len(x)),
        n_dropped_rows=int(n_input - len(x)),
        kept_covariate_cols=kept_cov_cols,
        dropped_covariate_cols=dropped_cov_cols,
        n_imputed_methylation_values=n_imputed,
        methylation_imputation="within_piece_mean" if n_imputed else "none",
        observed_probe_mask=obs_probe_mask,
        n_dropped_unobserved_probes=int((~obs_probe_mask).sum()),
    )
    return Piece(
        name=name,
        Br=Br.astype(dtype),
        xr=xr.astype(np.float64),
        dof=int(max(len(x) - rank - 1, 1)),
        clusters=cl_arr,
        sample_ids=sid_arr,
        meta=info_meta,
    )


def family_fold_assignments(family: Sequence, n_splits: int = 2, seed: int = 0) -> dict:
    """Assign globally unique family IDs to folds, reusable across exposure fields.

    Construct this map once on the union of family IDs when follow-up samples
    differ from birth samples. Reusing only a random seed is not sufficient.
    """
    fams = np.unique(np.asarray(family))
    if n_splits < 2 or len(fams) < n_splits:
        raise ValueError("At least two nonempty family-disjoint folds are required.")
    return dict(zip(fams, np.random.default_rng(seed).permutation(len(fams)) % n_splits))


def family_split(
    name: str,
    B: np.ndarray,
    x: np.ndarray,
    Z: Optional[np.ndarray],
    family: Sequence,
    n_splits: int = 2,
    seed: int = 0,
    sample_ids: Optional[Sequence] = None,
    fold_assignments: Optional[dict] = None,
    **kw,
) -> List[Piece]:
    """Split one cohort into family-disjoint parts, residualising each part separately.

    Family identifiers are automatically preserved on each returned Piece so that
    downstream bootstrap and permutation inference respects family clustering.
    """
    family = np.asarray(family)
    sid_arr = None if sample_ids is None else np.asarray(sample_ids)
    fams = np.unique(family)
    if len(fams) < n_splits:
        raise ValueError(f"{name}: cannot create {n_splits} disjoint splits from {len(fams)} unique families.")
    lab = family_fold_assignments(family, n_splits, seed) if fold_assignments is None else fold_assignments
    if any(f not in lab for f in fams) or any(lab[f] not in range(n_splits) for f in fams):
        raise ValueError("fold_assignments must map every family to a fold in range(n_splits).")
    part = np.array([lab[f] for f in family])
    out = []
    for s in range(n_splits):
        ix = part == s
        out.append(
            make_piece(
                f"{name}|split{s}",
                np.asarray(B)[ix],
                np.asarray(x)[ix],
                None if Z is None else np.asarray(Z)[ix],
                clusters=family[ix],
                sample_ids=None if sid_arr is None else sid_arr[ix],
                **kw,
            )
        )
    return out


def pooled_sigma(pieces: Sequence[Piece], floor: float = 1e-4) -> np.ndarray:
    """Pooled residual standard deviation per CpG across pieces."""
    ss = sum((p.Br.astype(np.float64) ** 2).sum(0) for p in pieces)
    dof = sum(p.dof for p in pieces)
    return np.sqrt(np.maximum(ss / dof, floor ** 2))


class FactorMetric:
    """Low-rank factor plus diagonal shrinkage covariance Sigma = diag(s) (F F' + diag(D)) diag(s).

    Fitted on an independent reference panel after covariate residualisation.
    Uses the Woodbury matrix identity for O(P r^2) chunked inverse quadratic forms.
    """

    def __init__(self, sigma: np.ndarray, F: Optional[np.ndarray] = None, D: Optional[np.ndarray] = None):
        self.s = np.asarray(sigma, float)
        P = len(self.s)
        self.F = np.zeros((P, 0)) if F is None else np.asarray(F, float)
        self.D = np.ones(P) if D is None else np.asarray(D, float)
        r = self.F.shape[1]
        self.K = np.eye(r) + self.F.T @ (self.F / self.D[:, None]) if r else np.zeros((0, 0))
        self.Kc = linalg.cho_factor(self.K) if r else None

    @classmethod
    def fit(
        cls,
        Bref_resid: np.ndarray,
        rank: int = 20,
        shrinkage: float = 0.15,
        sigma: Optional[np.ndarray] = None,
    ) -> "FactorMetric":
        X = np.asarray(Bref_resid, float)
        n = X.shape[0]
        s = X.std(0, ddof=1) if sigma is None else np.asarray(sigma, float)
        s = np.maximum(s, 1e-4)
        Xs = X / s
        if rank == 0 or n <= 2:
            return cls(s)
        _, sv, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
        r = min(rank, n - 2, len(sv))
        F = np.sqrt(1 - shrinkage) * (Vt[:r].T * sv[:r] / np.sqrt(n - 1))
        D = np.maximum(1.0 - (F ** 2).sum(1), shrinkage)
        return cls(s, F, D)

    def diag_part(self, a_chunk: np.ndarray, b_chunk: np.ndarray, cols) -> np.ndarray:
        w = 1.0 / (self.s[cols] ** 2 * self.D[cols])
        return a_chunk.T @ (b_chunk * w[:, None]) if a_chunk.ndim == 2 else float((a_chunk * w) @ b_chunk)

    def proj_part(self, a_chunk: np.ndarray, cols) -> np.ndarray:
        if not self.F.shape[1]:
            return np.zeros((0,) + a_chunk.shape[1:])
        return (self.F[cols] / (self.D[cols] * self.s[cols])[:, None]).T @ a_chunk

    def finish(self, diag_acc: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
        if not self.F.shape[1]:
            return diag_acc
        return diag_acc - pa.T @ linalg.cho_solve(self.Kc, pb)

    def quad(self, u: np.ndarray, v: np.ndarray) -> float:
        cols = slice(None)
        return float(
            self.finish(
                np.atleast_2d(self.diag_part(u[:, None], v[:, None], cols)),
                self.proj_part(u[:, None], cols),
                self.proj_part(v[:, None], cols),
            )[0, 0]
        )

    def sigma_apply(self, W: np.ndarray) -> np.ndarray:
        Ws = W * self.s[:, None]
        out = self.F @ (self.F.T @ Ws) + Ws * self.D[:, None]
        return out * self.s[:, None]

    def factor_scores(self, B: np.ndarray) -> np.ndarray:
        """Posterior-mean latent factor scores K^-1 F'D^-1 (b/s) for each sample row of B."""
        if not self.F.shape[1]:
            return np.zeros((B.shape[0], 0))
        Bc = np.where(np.isfinite(B), B, 0.0) - np.nanmean(B, axis=0)
        proj = (Bc / self.s) @ (self.F / self.D[:, None])
        return linalg.cho_solve(self.Kc, proj.T).T


def _draw_design(
    piece: Piece,
    n_draw: int,
    mode: str,
    rng: np.random.Generator,
    cluster: Optional[np.ndarray] = None,
    shared_multipliers: Optional[Dict[object, np.ndarray]] = None,
):
    xr = piece.xr
    n = len(xr)
    U = np.empty((n, n_draw + 1))
    s = np.empty(n_draw + 1)
    U[:, 0] = xr
    s[0] = xr @ xr

    raw_cl = piece.clusters if cluster is None else cluster
    if raw_cl is None:
        cl_keys = np.array([f"{piece.name}__row_{i}" for i in range(n)], dtype=object)
    else:
        cl_keys = np.asarray(raw_cl, dtype=object)

    unique_keys, cl_inv = np.unique(cl_keys, return_inverse=True)
    G = len(unique_keys)

    if n_draw > 0:
        if shared_multipliers is not None:
            mult_mat = np.empty((G, n_draw), dtype=np.float64)
            for idx_g, k_val in enumerate(unique_keys):
                if k_val not in shared_multipliers:
                    if mode == "bootstrap":
                        shared_multipliers[k_val] = rng.exponential(size=n_draw)
                    elif mode == "permutation":
                        shared_multipliers[k_val] = rng.choice([-1.0, 1.0], size=n_draw)
                    else:
                        raise ValueError(f"Unsupported resampling mode: {mode}")
                mult_mat[idx_g] = shared_multipliers[k_val]
            for b in range(1, n_draw + 1):
                v = mult_mat[:, b - 1][cl_inv]
                if mode == "bootstrap":
                    v = v * (n / v.sum())
                    U[:, b] = v * xr
                    s[b] = (v * xr * xr).sum()
                else:
                    U[:, b] = v * xr
                    s[b] = xr @ xr
        else:
            for b in range(1, n_draw + 1):
                if mode == "bootstrap":
                    v = rng.exponential(size=G)[cl_inv]
                    v *= n / v.sum()
                    U[:, b] = v * xr
                    s[b] = (v * xr * xr).sum()
                elif mode == "permutation":
                    U[:, b] = rng.choice([-1.0, 1.0], size=G)[cl_inv] * xr
                    s[b] = xr @ xr
                else:
                    raise ValueError(f"Unsupported resampling mode: {mode}")
    return U, s


def crossfit_engine(
    pieces: Sequence[Piece],
    metric: FactorMetric,
    *,
    n_draw: int = 200,
    mode: str = "bootstrap",
    chunk: int = 4000,
    seed: int = 42,
    annotations: Optional[np.ndarray] = None,
    W: Optional[np.ndarray] = None,
    clusters: Optional[Dict[str, np.ndarray]] = None,
    shared_clusters: bool = False,
    pair_filter: Optional[Callable[[Piece, Piece], bool]] = None,
) -> dict:
    """Chunked cross-fitting U-statistic engine across independent pieces.

    Automatically uses ``piece.clusters`` when present, and optionally synchronizes
    cluster-level resampling weights across pieces that share family identifiers
    when ``shared_clusters=True``.
    """
    rng = np.random.default_rng(seed)
    m = len(pieces)
    P = pieces[0].Br.shape[1]
    shared_map: Optional[Dict[object, np.ndarray]] = {} if shared_clusters else None
    designs = [
        _draw_design(
            p,
            n_draw,
            mode,
            rng,
            None if clusters is None else clusters.get(p.name),
            shared_multipliers=shared_map,
        )
        for p in pieces
    ]
    nb = n_draw + 1
    r = metric.F.shape[1]
    diag = np.zeros((m, m, nb))
    proj = np.zeros((m, r, nb))
    A = 0 if annotations is None else annotations.shape[1]
    ann = np.zeros((m, m, A, nb))
    q = 0 if W is None else W.shape[1]
    theta = np.zeros((m, q, nb))
    for lo in range(0, P, chunk):
        cols = slice(lo, min(P, lo + chunk))
        fields = [(p.Br[:, cols].astype(np.float64).T @ U) / s for p, (U, s) in zip(pieces, designs)]
        wdiag = 1.0 / (metric.s[cols] ** 2 * metric.D[cols])
        wraw = 1.0 / metric.s[cols] ** 2
        for i in range(m):
            if r:
                proj[i] += metric.proj_part(fields[i], cols)
            if q:
                theta[i] += W[cols].T @ fields[i]
            for k in range(i + 1, m):
                prod = fields[i] * fields[k]
                diag[i, k] += wdiag @ prod
                if A:
                    ann[i, k] += (annotations[cols] * wraw[:, None]).T @ prod
    requested_pairs = [
        (i, k)
        for i, k in combinations(range(m), 2)
        if pair_filter is None or pair_filter(pieces[i], pieces[k])
    ]
    def disjoint(i, k):
        a, b = pieces[i], pieces[k]
        for attr in (("sample_ids", "clusters") if shared_clusters else ("sample_ids",)):
            av, bv = getattr(a, attr), getattr(b, attr)
            if av is not None and bv is not None and set(av).intersection(bv):
                return False
        return True

    # In shared-family analyses, resampling and point-estimate independence
    # are separate requirements. Do not include within-family noise products.
    pairs = [(i, k) for i, k in requested_pairs if disjoint(i, k)]
    if not pairs:
        raise ValueError("No independent pairs remain. Use common family-disjoint folds across related exposure fields.")
    Q = np.zeros((m, m, nb))
    for i, k in pairs:
        if r:
            Kinv_pk = linalg.cho_solve(metric.Kc, proj[k])
            Q[i, k] = diag[i, k] - np.einsum("rb,rb->b", proj[i], Kinv_pk)
        else:
            Q[i, k] = diag[i, k]
    return dict(
        Q=Q,
        ann=ann,
        theta=theta,
        pairs=pairs,
        weights=np.array([p.weight() for p in pieces]),
        names=[p.name for p in pieces],
        n_draw=n_draw,
        mode=mode,
        n_excluded_overlap_pairs=len(requested_pairs) - len(pairs),
    )


def _pair_average(M: np.ndarray, pairs, w) -> np.ndarray:
    if not pairs:
        raise ValueError("No independent pairs for this contrast; use common family-disjoint folds.")
    num = 0.0
    den = 0.0
    for i, k in pairs:
        ww = w[i] * w[k]
        num = num + ww * M[i, k]
        den += ww
    return num / den


def _summarise(draws: np.ndarray, mode: str, level: float = 0.95) -> dict:
    est = float(draws[0]) if np.isfinite(draws[0]) else np.nan
    rest = draws[1:]
    fin_rest = rest[np.isfinite(rest)]
    if len(rest) == 0:
        return dict(estimate=est, identifiable=bool(np.isfinite(est)))
    if mode == "bootstrap":
        if not np.isfinite(est) or len(fin_rest) < max(5, int(0.5 * len(rest))):
            return dict(
                estimate=np.nan,
                ci_low=np.nan,
                ci_high=np.nan,
                se=np.nan,
                identifiable=False,
                valid_draw_fraction=float(len(fin_rest) / len(rest)),
            )
        lo, hi = np.quantile(fin_rest, [(1 - level) / 2, (1 + level) / 2])
        return dict(
            estimate=est,
            ci_low=float(lo),
            ci_high=float(hi),
            se=float(fin_rest.std(ddof=1)),
            identifiable=True,
            valid_draw_fraction=float(len(fin_rest) / len(rest)),
        )
    if not np.isfinite(est) or len(fin_rest) == 0:
        return dict(
            estimate=np.nan,
            p_perm_one_sided=np.nan,
            null_mean=np.nan,
            null_sd=np.nan,
            identifiable=False,
        )
    p = (1 + np.sum(fin_rest >= est)) / (len(fin_rest) + 1)
    return dict(
        estimate=est,
        p_perm_one_sided=float(p),
        null_mean=float(fin_rest.mean()),
        null_sd=float(fin_rest.std(ddof=1)) if len(fin_rest) > 1 else 0.0,
        identifiable=True,
    )


def _ratio_summary(num: np.ndarray, den: np.ndarray, mode: str, min_den: float = 1e-12) -> dict:
    """Summarize a positive-denominator ratio and its bootstrap uncertainty.

    When bootstrap draws are available (`mode == 'bootstrap'` and `n_draw >= 20`),
    both the point estimate and confidence interval require at least 97.5% of
    denominator draws to be positive with a positive lower 2.5% quantile.
    When denominator uncertainty is not assessed (`mode == 'permutation'` or
    `n_draw < 20`), `estimate` reports the finite point ratio if the point
    denominator is positive, while confidence interval bounds remain NaN and
    `identifiable` is False.
    """
    out = np.full_like(num, np.nan, dtype=np.float64)
    valid = np.isfinite(num) & np.isfinite(den) & (den > min_den)
    out[valid] = num[valid] / den[valid]
    point = float(out[0])
    rest = den[1:]
    finite = rest[np.isfinite(rest)]
    lo, hi = (np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan))
    assessed = mode == "bootstrap" and len(rest) >= 20
    identified = bool(assessed and valid[0] and np.mean(np.isfinite(rest) & (rest > min_den)) >= 0.975 and lo > min_den)
    if identified:
        result = _summarise(out, mode)
    else:
        est_val = point if (not assessed and valid[0]) else np.nan
        result = dict(estimate=est_val, ci_low=np.nan, ci_high=np.nan, se=np.nan)
    result.update(
        point_ratio=point,
        identifiable=identified,
        denominator_ci_low=float(lo) if assessed else np.nan,
        denominator_ci_high=float(hi) if assessed else np.nan,
        reason="positive_denominator"
        if identified
        else ("denominator_uncertainty_not_assessed" if not assessed else "denominator_not_separated_from_zero"),
    )
    return result


def total_information(engine: dict) -> dict:
    """Unbiased cross-fitted U-statistic estimate of V_total = delta' Sigma^-1 delta."""
    v = _pair_average(engine["Q"], engine["pairs"], engine["weights"])
    return _summarise(v, engine["mode"])


def clock_visibility(engine: dict, metric: FactorMetric, W: np.ndarray, ridge: float = 1e-8) -> dict:
    """Estimate V_S, V_total, and clock-visible fraction rho_S = V_S / V_total for S = span(W)."""
    G = W.T @ metric.sigma_apply(W)
    G = (G + G.T) / 2 + ridge * np.trace(G) / len(G) * np.eye(len(G))
    Gc = linalg.cho_factor(G)
    th = engine["theta"]
    m = th.shape[0]
    QS = np.zeros((m, m, th.shape[2]))
    for i, k in engine["pairs"]:
        QS[i, k] = np.einsum("qb,qb->b", th[i], linalg.cho_solve(Gc, th[k]))
    VS = _pair_average(QS, engine["pairs"], engine["weights"])
    VT = _pair_average(engine["Q"], engine["pairs"], engine["weights"])
    rho_summary = _ratio_summary(VS, VT, engine["mode"])
    return dict(
        V_S=_summarise(VS, engine["mode"]),
        V_total=_summarise(VT, engine["mode"]),
        rho_S=rho_summary,
    )


def stratified_enrichment(engine: dict, in_annot: np.ndarray, bins: np.ndarray) -> dict:
    """Bin-matched variance-standardized per-CpG energy enrichment of a genomic annotation."""
    E = _pair_average(engine["ann"], engine["pairs"], engine["weights"])
    nbins = int(bins.max()) + 1
    counts = np.bincount(bins * 2 + in_annot.astype(int), minlength=2 * nbins).reshape(nbins, 2)
    Eb = E.reshape(nbins, 2, -1)
    obs = Eb[:, 1, :].sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_cpg_bg = np.where(counts[:, 0:1] > 0, Eb[:, 0, :] / np.maximum(counts[:, 0:1], 1), 0.0)
    exp_ = (per_cpg_bg * counts[:, 1:2]).sum(0)
    enr_sum = _ratio_summary(obs, exp_, engine["mode"])
    sh_sum = _ratio_summary(obs, E.sum(0), engine["mode"])
    return dict(
        enrichment=enr_sum,
        annotation_energy=_summarise(obs, engine["mode"]),
        share_of_total=sh_sum,
        n_annot=int(in_annot.sum()),
    )


def annotation_design(in_annot: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """One-hot P x (2*nbins) matrix of (bin, membership) categories."""
    nbins = int(bins.max()) + 1
    cat = bins * 2 + in_annot.astype(int)
    out = np.zeros((len(cat), 2 * nbins), dtype=np.float32)
    out[np.arange(len(cat)), cat] = 1
    return out


def crossfit_alignment(
    pieces_a: Sequence[Piece],
    pieces_b: Sequence[Piece],
    metric: FactorMetric,
    return_draws: bool = False,
    **kw,
) -> dict:
    """Cross-fitted directional cosine alignment between two exposure fields in metric M.

    When either exposure field has non-positive cross-fitted energy (V_aa <= 0 or V_bb <= 0),
    the normalized directional cosine is not identifiable and its point estimate is returned
    as ``np.nan`` with ``identifiable=False``, while the unbiased inner products ``V_aa``,
    ``V_bb``, and ``V_ab`` are always reported on their native scale.
    """
    if len(pieces_a) < 2 or len(pieces_b) < 2:
        raise ValueError("crossfit_alignment requires at least 2 independent pieces in each group to estimate V_aa and V_bb.")
    allp = list(pieces_a) + list(pieces_b)
    na = len(pieces_a)
    kw.setdefault("shared_clusters", True)
    eng = crossfit_engine(allp, metric, **kw)
    w = eng["weights"]
    Q = eng["Q"]
    aa = [(i, k) for i, k in eng["pairs"] if i < na and k < na]
    bb = [(i, k) for i, k in eng["pairs"] if i >= na and k >= na]
    ab = [(i, k) for i, k in eng["pairs"] if i < na <= k]
    Vaa = _pair_average(Q, aa, w)
    Vbb = _pair_average(Q, bb, w)
    Vab = _pair_average(Q, ab, w)

    den = np.full_like(Vab, np.nan, dtype=np.float64)
    pos = (Vaa > 1e-12) & (Vbb > 1e-12)
    den[pos] = np.sqrt(Vaa[pos] * Vbb[pos])
    cos_summary = _ratio_summary(Vab, den, eng["mode"])

    result = dict(
        cosine=cos_summary,
        V_aa=_summarise(Vaa, eng["mode"]),
        V_bb=_summarise(Vbb, eng["mode"]),
        V_ab=_summarise(Vab, eng["mode"]),
        n_pairs=dict(aa=len(aa), bb=len(bb), ab=len(ab)),
        n_excluded_overlap_pairs=eng["n_excluded_overlap_pairs"],
    )
    if return_draws:
        result["draws"] = dict(V_aa=Vaa, V_bb=Vbb, V_ab=Vab, mode=eng["mode"])
    return result


def memory_projection(
    pieces_birth: Sequence[Piece],
    pieces_t: Sequence[Piece],
    metric: FactorMetric,
    **kw,
) -> dict:
    """Genome-wide memory retention ratio gamma(t) = <delta_0, delta_t>_M / <delta_0, delta_0>_M."""
    keep_draws = kw.pop("return_draws", False)
    res = crossfit_alignment(pieces_birth, pieces_t, metric, return_draws=True, **kw)
    draws = res["draws"]
    gamma = _ratio_summary(draws["V_ab"], draws["V_aa"], draws["mode"])
    res.update(gamma_t=gamma, gamma_t_point=gamma["estimate"], gamma_t_identifiable=gamma["identifiable"])
    if not keep_draws:
        res.pop("draws")
    return res


def _ellipsoid_max_norm(a: np.ndarray, V: np.ndarray, level: float) -> float:
    """Exact maximum Euclidean norm ||theta||_2 over the Wald ellipsoid
    {theta = a + V^{1/2} u : ||u||_2^2 <= chi2_k(level)}.

    Solves the trust-region subproblem in the eigenbasis of V, including the
    exact Moré-Sorensen boundary/hard case when a is zero or orthogonal to the
    dominant eigenspace of V.
    """
    a = np.asarray(a, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    k = len(a)
    if k == 0:
        return 0.0
    c = float(stats.chi2.ppf(level, k))
    if c <= 0.0:
        return float(np.linalg.norm(a))

    V_sym = 0.5 * (V + V.T)
    ev, Q = np.linalg.eigh(V_sym)
    ev = np.maximum(ev, 0.0)
    lam_max = float(ev[-1])
    if lam_max <= 0.0:
        return float(np.linalg.norm(a))

    q = Q.T @ a
    tol = 1e-12 * max(1.0, lam_max)
    top_mask = ev >= (lam_max - tol)
    other_mask = ~top_mask

    q_top_sq = float(np.sum(q[top_mask] ** 2))
    lam_q_top = lam_max * q_top_sq
    lam_q_all = float(np.sum(ev * (q ** 2)))

    # Hard case / boundary check: a has zero (or negligible) projection onto top eigenspace
    if lam_q_top <= 1e-28 * max(1.0, lam_max ** 2):
        if np.any(other_mask):
            gap = lam_max - ev[other_mask]
            w_other_sq = float(np.sum(ev[other_mask] * (q[other_mask] ** 2) / (gap ** 2)))
        else:
            w_other_sq = 0.0
        if w_other_sq <= c:
            # Exact Moré-Sorensen hard-case solution on the boundary nu = lam_max
            if np.any(other_mask):
                coord_other_sq = float(np.sum((lam_max * q[other_mask] / (lam_max - ev[other_mask])) ** 2))
            else:
                coord_other_sq = 0.0
            rem = max(0.0, c - w_other_sq)
            return float(np.sqrt(coord_other_sq + lam_max * rem))

    # Secular equation: phi(nu) = sum_i (ev_i * q_i^2) / (nu - ev_i)^2 = c for nu > lam_max
    def phi(nu: float) -> float:
        return float(np.sum((ev * (q ** 2)) / ((nu - ev) ** 2)))

    lo = lam_max + np.sqrt(max(lam_q_top, 0.0) / c)
    hi = lam_max + np.sqrt(max(lam_q_all, 1e-30) / c)
    if lo <= lam_max:
        # Non-hard case with q_top == 0 but w_other_sq > c: find lower bracket above lam_max
        step = 1e-12 * lam_max
        while phi(lam_max + step) <= c and step > 1e-15 * lam_max:
            step *= 0.1
        lo = lam_max + step
    while phi(hi) > c:
        hi = lam_max + 2.0 * (hi - lam_max)

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        if phi(mid) > c:
            lo = mid
        else:
            hi = mid

    nu_star = 0.5 * (lo + hi)
    coords = (nu_star / (nu_star - ev)) * q
    return float(np.linalg.norm(coords))


def subspace_equivalence(
    theta_list: Sequence[np.ndarray],
    cov_list: Sequence[np.ndarray],
    clock_corr: np.ndarray,
    explained: float = 0.99,
    dims=(1, 3, 5, 10),
    level: float = 0.95,
    random_effects: bool = True,
) -> dict:
    """Simultaneous Wald-ellipsoid equivalence bound for the whitened clock subspace."""
    if len(theta_list) < 2 or len(theta_list) != len(cov_list):
        raise ValueError("At least two matched effect vectors and covariance matrices are required.")
    if not 0 < explained <= 1 or not 0 < level < 1 or any(k < 1 for k in dims):
        raise ValueError("Use 0 < explained <= 1, 0 < level < 1 and positive dimensions.")
    clock_corr = np.asarray(clock_corr, dtype=float)
    q = len(clock_corr)
    if clock_corr.shape != (q, q) or not np.isfinite(clock_corr).all():
        raise ValueError("clock_corr must be a finite square matrix.")
    if not np.allclose(clock_corr, clock_corr.T):
        raise ValueError("clock_corr must be symmetric.")
    ev, U = np.linalg.eigh(clock_corr)
    o = ev.argsort()[::-1]
    ev, U = ev[o], U[:, o]
    pos = ev > 1e-10 * max(ev[0], 1.0)
    if not pos.any() or ev.min() < -1e-10 * max(ev[0], 1.0):
        raise ValueError("clock_corr must be positive semidefinite with nonzero rank.")
    ev, U = ev[pos], U[:, pos]
    r = int(min(np.searchsorted(np.cumsum(ev) / ev.sum(), explained) + 1, len(ev)))
    Wh = U[:, :r] / np.sqrt(ev[:r])
    T, V = [], []
    for t, c in zip(theta_list, cov_list):
        t, c = np.asarray(t, float), np.asarray(c, float)
        if t.shape != (q,) or c.shape != (q, q) or not np.isfinite(t).all() or not np.isfinite(c).all():
            raise ValueError("Effect and covariance dimensions must match the clock metric.")
        if not np.allclose(c, c.T):
            raise ValueError("Slope covariance must be symmetric.")
        vv = Wh.T @ c @ Wh
        eig = np.linalg.eigvalsh(vv)
        if eig.min() <= max(float(eig.max()), np.finfo(float).tiny) * 1e-12:
            raise ValueError("Slope covariance is singular or ill-conditioned in the requested subspace. Restrict to a prespecified estimable subspace before equivalence inference.")
        T.append(Wh.T @ t)
        V.append(vv)
    if random_effects and len(T) > 2:
        tau2 = np.zeros(r)
        for a in range(r):
            y = np.array([t[a] for t in T])
            v = np.maximum(np.array([vv[a, a] for vv in V]), 1e-12)
            w = 1 / v
            mu = (w * y).sum() / w.sum()
            Qa = (w * (y - mu) ** 2).sum()
            tau2[a] = max(0.0, (Qa - (len(y) - 1)) / max(w.sum() - (w ** 2).sum() / w.sum(), 1e-12))
        V = [vv + np.diag(tau2) for vv in V]
    precision = [np.linalg.solve(vv, np.eye(r)) for vv in V]
    Ps = sum(precision)
    Vp = np.linalg.solve(Ps, np.eye(r))
    tp = Vp @ sum(pp @ t for t, pp in zip(T, precision))
    wald_T = float(tp @ np.linalg.solve(Vp, tp))
    out = dict(r=r, wald_T=wald_T, df=r)
    out["wald_p"] = float(stats.chi2.sf(out["wald_T"], r))
    out["bounds"] = {
        int(k): _ellipsoid_max_norm(tp[:k], Vp[:k, :k], level) for k in list(dims) + [r] if k <= r
    }
    out["debiased_VS"] = float(tp @ tp - np.trace(Vp))
    return out


def quantile_bins(*covariates: np.ndarray, q: int = 5) -> np.ndarray:
    """Cross-classified quantile bins for matched genomic enrichment."""
    code = np.zeros(len(covariates[0]), dtype=np.int64)
    for c in covariates:
        c = np.asarray(c)
        if c.dtype.kind in "iub" and len(np.unique(c)) <= 10:
            b = np.unique(c, return_inverse=True)[1]
            k = b.max() + 1
        else:
            edges = np.quantile(c, np.linspace(0, 1, q + 1)[1:-1])
            b = np.searchsorted(edges, c)
            k = q
        code = code * k + b
    return np.unique(code, return_inverse=True)[1]


def dl_and_reml_mhksj_1d(y: np.ndarray, v: np.ndarray) -> dict:
    """DerSimonian-Laird and REML + modified Hartung-Knapp-Sidik-Jonkman (mHKSJ) 1D meta-analysis."""
    y = np.asarray(y, dtype=float)
    v = np.maximum(np.asarray(v, dtype=float), 1e-12)
    m = len(y)
    w = 1.0 / v
    mu_fe = float(np.sum(w * y) / np.sum(w))
    q_stat = float(np.sum(w * (y - mu_fe) ** 2))
    df = max(m - 1, 1)
    c_val = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2_dl = max(0.0, (q_stat - df) / max(c_val, 1e-12)) if m > 1 else 0.0
    w_dl = 1.0 / (v + tau2_dl)
    mu_dl = float(np.sum(w_dl * y) / np.sum(w_dl))
    se_dl = float(np.sqrt(1.0 / np.sum(w_dl)))
    z_dl = mu_dl / se_dl
    p_dl = float(2.0 * stats.norm.sf(abs(z_dl)))

    if m > 1:
        def nll_reml(t2: float) -> float:
            wt = 1.0 / (v + t2)
            mut = np.sum(wt * y) / np.sum(wt)
            return 0.5 * (
                np.sum(np.log(v + t2))
                + np.log(np.sum(wt))
                + np.sum(wt * (y - mut) ** 2)
            )
        opt = optimize.minimize_scalar(
            nll_reml, bounds=(0.0, max(10.0 * np.var(y) + 1.0, 1.0)), method="bounded"
        )
        tau2_reml = float(max(0.0, opt.x))
    else:
        tau2_reml = 0.0

    w_re = 1.0 / (v + tau2_reml)
    mu_re = float(np.sum(w_re * y) / np.sum(w_re))
    se_re_raw = float(np.sqrt(1.0 / np.sum(w_re)))
    if m > 1:
        q_hksj = float(np.sum(w_re * (y - mu_re) ** 2) / (m - 1))
        scale_mhksj = max(1.0, q_hksj)
        se_mhksj = float(np.sqrt(scale_mhksj / np.sum(w_re)))
        t_stat = mu_re / max(se_mhksj, 1e-12)
        p_mhksj = float(2.0 * stats.t.sf(abs(t_stat), df=m - 1))
        t_crit95 = float(stats.t.ppf(0.975, df=m - 1))
        t_crit90 = float(stats.t.ppf(0.95, df=m - 1))
        ci_lo_mhksj = mu_re - t_crit95 * se_mhksj
        ci_hi_mhksj = mu_re + t_crit95 * se_mhksj
        ub95_mhksj = abs(mu_re) + t_crit90 * se_mhksj
    else:
        se_mhksj = se_re_raw
        p_mhksj = p_dl
        ci_lo_mhksj = mu_re - 1.96 * se_re_raw
        ci_hi_mhksj = mu_re + 1.96 * se_re_raw
        ub95_mhksj = abs(mu_re) + stats.norm.ppf(0.95) * se_re_raw

    i2 = max(0.0, (q_stat - df) / max(q_stat, 1e-12)) * 100.0 if q_stat > 0 else 0.0
    return dict(
        estimate=mu_dl,
        se=se_dl,
        ci_low=mu_dl - 1.96 * se_dl,
        ci_high=mu_dl + 1.96 * se_dl,
        abs_ub95=abs(mu_dl) + stats.norm.ppf(0.95) * se_dl,
        z=z_dl,
        p=p_dl,
        tau2_dl=tau2_dl,
        reml_estimate=mu_re,
        reml_mhksj_se=se_mhksj,
        reml_mhksj_ci_low=ci_lo_mhksj,
        reml_mhksj_ci_high=ci_hi_mhksj,
        reml_mhksj_abs_ub95=ub95_mhksj,
        reml_mhksj_p=p_mhksj,
        tau2_reml=tau2_reml,
        I2=i2,
    )
