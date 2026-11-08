"""Score-space clock portfolio visibility and candidate-subspace energy decomposition."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import warnings
import numpy as np
from scipy import linalg

from .core import dl_and_reml_mhksj_1d


def _svd_ortho_basis(X_des: np.ndarray, tol: float = 1e-8) -> Tuple[np.ndarray, int]:
    """Rank-revealing SVD orthonormal column basis for design matrix X_des."""
    u_svd, s_svd, _ = linalg.svd(X_des, full_matrices=False)
    if len(s_svd) == 0 or s_svd[0] <= 0:
        return np.zeros((X_des.shape[0], 0)), 0
    rank = int(np.sum(s_svd > tol * s_svd[0]))
    return u_svd[:, :rank], rank


@dataclass
class ClockPortfolioMetric:
    """Reference correlation and whitening operator for a portfolio of K clocks.

    Attributes
    ----------
    clock_names : List[str]
        Names of the K clocks.
    scale : np.ndarray
        (K,) pooled standard deviation per clock.
    corr : np.ndarray
        (K x K) reference correlation matrix.
    corr_reg : np.ndarray
        (K x K) ridge-regularised correlation matrix (1 - gamma) * corr + gamma * I_K.
    whitening : np.ndarray
        (K x K) whitening matrix P_w = U * diag(1 / sqrt(eigvals)) ordered by descending eigenvalue.
    k_eff : int
        Number of eigenvalues of ``corr`` exceeding ``eig_threshold``.
    shrinkage : float
        Ridge regularisation parameter gamma.
    """
    clock_names: List[str]
    scale: np.ndarray
    corr: np.ndarray
    corr_reg: np.ndarray
    whitening: np.ndarray
    k_eff: int
    shrinkage: float

    @classmethod
    def fit(
        cls,
        reference_matrices: Sequence[np.ndarray],
        clock_names: Optional[Sequence[str]] = None,
        shrinkage: float = 0.10,
        eig_threshold: float = 0.05,
    ) -> "ClockPortfolioMetric":
        """Fit a clock portfolio metric from one or more reference (n_m x K) score matrices."""
        mats = [np.asarray(M, dtype=np.float64) for M in reference_matrices if len(M) >= 5]
        if not mats:
            raise ValueError("At least one reference score matrix with >= 5 samples is required.")
        q = mats[0].shape[1]
        names = [f"Clock_{j}" for j in range(q)] if clock_names is None else list(clock_names)

        sd_list, w_list = [], []
        for M in mats:
            M_imp = M.copy()
            for j in range(q):
                col = M_imp[:, j]
                fin = np.isfinite(col)
                if not fin.all():
                    M_imp[~fin, j] = float(np.median(col[fin])) if fin.any() else 0.0
            sd_list.append(np.maximum(M_imp.std(axis=0, ddof=1), 1e-6))
            w_list.append(max(len(M_imp) - 1, 1))
        s_clk = np.sqrt(np.average(np.vstack(sd_list) ** 2, axis=0, weights=w_list))

        z_blocks = []
        for M in mats:
            M_imp = M.copy()
            for j in range(q):
                col = M_imp[:, j]
                fin = np.isfinite(col)
                if not fin.all():
                    M_imp[~fin, j] = float(np.median(col[fin])) if fin.any() else 0.0
            C = M_imp / s_clk
            z_blocks.append(C - C.mean(axis=0, keepdims=True))

        Z_all = np.vstack(z_blocks)
        G_raw = (Z_all.T @ Z_all) / max(len(Z_all) - 1, 1)
        d_std = np.maximum(np.sqrt(np.diag(G_raw)), 1e-8)
        G_corr = G_raw / np.outer(d_std, d_std)
        np.fill_diagonal(G_corr, 1.0)
        G_reg = (1.0 - shrinkage) * G_corr + shrinkage * np.eye(q)

        eigvals, eigvecs = linalg.eigh(G_reg)
        order = np.argsort(eigvals)[::-1]
        eigvals, eigvecs = eigvals[order], eigvecs[:, order]
        P_w = eigvecs / np.sqrt(np.maximum(eigvals, 1e-12))[None, :]
        k_eff = int((linalg.eigvalsh(G_corr) > eig_threshold).sum())
        return cls(
            clock_names=names,
            scale=s_clk,
            corr=G_corr,
            corr_reg=G_reg,
            whitening=P_w,
            k_eff=k_eff,
            shrinkage=shrinkage,
        )


def clock_score_visibility(
    cohort_scores: Sequence[np.ndarray],
    cohort_exposures: Sequence[np.ndarray],
    cohort_covariates: Optional[Sequence[Optional[np.ndarray]]] = None,
    cohort_clusters: Optional[Sequence[Optional[Sequence]]] = None,
    metric: Optional[ClockPortfolioMetric] = None,
    clock_names: Optional[Sequence[str]] = None,
    shrinkage: float = 0.10,
    n_boot: int = 1000,
    seed: int = 42,
    allow_in_sample_metric: bool = False,
) -> dict:
    """Evaluate cross-cohort energy and held-out clock-combination slopes.

    Operates directly on sample-by-clock score matrices (such as ``MethylOmniResult@scores``),
    supporting both linear and nonlinear epigenetic clocks.

    Returns
    -------
    dict
        Dictionary containing ``V_S``, ``V_S_se``, ``V_S_ci_low``, ``V_S_ci_high``,
        ``sqrt_V_S``, ``sqrt_V_S_ub95``, ``PC1_meta``, ``LOCO_meta`` (pooled with exact
        within-cohort slope covariance via DerSimonian-Laird and REML-mHKSJ), and
        ``strongest_single_clock``.

    Cohorts must be family-disjoint. Cluster labels are local to each cohort.
    Supply a metric fitted on an independent reference. An explicitly opted-in
    in-sample metric is exploratory and has no fixed-metric unbiasedness guarantee.
    LOCO intervals describe held-out projections, not simultaneous bounds over
    every possible clock combination.
    """
    if len(cohort_scores) != len(cohort_exposures):
        raise ValueError("cohort_scores and cohort_exposures must have the same length.")
    if metric is None:
        if not allow_in_sample_metric:
            raise ValueError("Supply an independent reference metric, or set allow_in_sample_metric=True for exploratory analysis.")
        warnings.warn("The metric is estimated from the analysis cohorts; fixed-metric unbiasedness is not guaranteed.", UserWarning, stacklevel=2)
        metric = ClockPortfolioMetric.fit(cohort_scores, clock_names=clock_names, shrinkage=shrinkage)
        metric_source = "analysis_cohorts"
    else:
        metric_source = "supplied_reference"

    q = len(metric.clock_names)
    P_w = metric.whitening
    s_clk = metric.scale
    cov_list_in = [None] * len(cohort_scores) if cohort_covariates is None else list(cohort_covariates)
    cl_list_in = [None] * len(cohort_scores) if cohort_clusters is None else list(cohort_clusters)
    if len(cov_list_in) != len(cohort_scores) or len(cl_list_in) != len(cohort_scores):
        raise ValueError("Covariate and cluster lists must match the number of cohorts.")
    if clock_names is not None and list(clock_names) != metric.clock_names:
        raise ValueError("clock_names must match the reference metric order.")

    rng = np.random.default_rng(seed)
    thetas_w, ses_w, covs_w, thetas_raw, ses_raw, weights, n_samps = [], [], [], [], [], [], []
    boot_thetas_w = []
    covariance_methods, cluster_counts = [], []

    for C_in, x_in, Z_in, cl_in in zip(cohort_scores, cohort_exposures, cov_list_in, cl_list_in):
        C = np.asarray(C_in, dtype=np.float64) / s_clk
        x = np.asarray(x_in, dtype=np.float64)
        if C.ndim != 2 or C.shape != (len(x), q):
            raise ValueError("Each score matrix must have one row per exposure and one column per reference clock.")
        ok = np.isfinite(x) & np.isfinite(C).all(axis=1)
        if Z_in is not None:
            Z = np.asarray(Z_in, dtype=np.float64)
            if Z.ndim == 1:
                Z = Z[:, None]
            ok = ok & np.isfinite(Z).all(axis=1)
            X_des = np.column_stack([np.ones(int(ok.sum())), Z[ok]])
        else:
            X_des = np.ones((int(ok.sum()), 1), dtype=np.float64)

        if ok.sum() < 10 or np.std(x[ok]) < 1e-8:
            continue

        Q, rank_z = _svd_ortho_basis(X_des)
        xr = x[ok] - Q @ (Q.T @ x[ok])
        Cr = C[ok] - Q @ (Q.T @ C[ok])
        ssx = float(xr @ xr)
        if ssx <= 1e-8:
            continue

        th_raw = (Cr.T @ xr) / ssx
        Cw = Cr @ P_w
        th_w = P_w.T @ th_raw
        dof = max(int(ok.sum()) - rank_z - 1, 1)
        resid_raw = Cr - np.outer(xr, th_raw)
        resid_w = Cw - np.outer(xr, th_w)

        n_ok = int(ok.sum())
        if cl_in is not None:
            if len(cl_in) != len(x):
                raise ValueError("Cluster IDs must match cohort sample rows.")
            cl_sub = np.asarray(cl_in)[ok]
            _, cl_inv = np.unique(cl_sub, return_inverse=True)
            n_cl = int(cl_inv.max()) + 1
            if n_cl < 3:
                raise ValueError("At least three independent clusters are required for cluster-robust inference.")
            scores = np.zeros((n_cl, q))
            np.add.at(scores, cl_inv, xr[:, None] * resid_raw)
            correction = n_cl / (n_cl - 1.0) * (n_ok - 1.0) / dof
            cov_raw = correction * (scores.T @ scores) / ssx ** 2
            covariance_methods.append("CR1_cluster")
        else:
            cl_inv = np.arange(n_ok)
            n_cl = n_ok
            leverage = np.sum(Q ** 2, axis=1) + xr ** 2 / ssx
            scores = xr[:, None] * resid_raw / np.maximum(1.0 - leverage, 1e-8)[:, None]
            cov_raw = (scores.T @ scores) / ssx ** 2
            covariance_methods.append("HC3")
        cov_w = P_w.T @ cov_raw @ P_w
        se_raw = np.sqrt(np.maximum(np.diag(cov_raw), 0.0))
        se_w = np.sqrt(np.maximum(np.diag(cov_w), 0.0))
        cluster_counts.append(n_cl)

        b_draws = np.empty((n_boot, q), dtype=np.float64)
        for b in range(n_boot):
            v = rng.exponential(size=n_cl)[cl_inv]
            v *= n_ok / v.sum()
            ux = v * xr
            sb = float(ux @ xr)
            b_draws[b] = (Cw.T @ ux) / sb

        thetas_w.append(th_w)
        ses_w.append(se_w)
        covs_w.append(cov_w)
        thetas_raw.append(th_raw)
        ses_raw.append(se_raw)
        weights.append(ssx)
        n_samps.append(n_ok)
        boot_thetas_w.append(b_draws)

    m = len(thetas_w)
    if m < 2:
        raise ValueError("At least 2 valid cohorts are required to compute cross-cohort U-statistics.")

    Th_w = np.vstack(thetas_w)
    SE_w = np.vstack(ses_w)
    Th_raw = np.vstack(thetas_raw)
    SE_raw = np.vstack(ses_raw)
    w = np.array(weights, dtype=np.float64)

    num, den = 0.0, 0.0
    b_vs = np.zeros(n_boot, dtype=np.float64)
    for i in range(m):
        for k in range(i + 1, m):
            ww = w[i] * w[k]
            num += ww * float(Th_w[i] @ Th_w[k])
            b_vs += ww * np.einsum("bd,bd->b", boot_thetas_w[i], boot_thetas_w[k])
            den += ww
    vs_est = num / den
    b_vs /= den
    vs_se = float(np.std(b_vs, ddof=1)) if n_boot > 1 else np.nan
    vs_ci_lo, vs_ci_hi = np.quantile(b_vs, [0.025, 0.975]) if n_boot > 1 else (np.nan, np.nan)
    sqrt_vs = float(np.sqrt(max(0.0, vs_est)))
    sqrt_vs_ub95 = float(np.sqrt(max(0.0, np.quantile(b_vs, 0.95)))) if n_boot > 1 else np.nan

    pc1_meta = dl_and_reml_mhksj_1d(Th_w[:, 0], SE_w[:, 0] ** 2)

    loco_slopes, loco_vars_full = [], []
    for j in range(m):
        idx_other = [i for i in range(m) if i != j]
        u_other = np.average(Th_w[idx_other], axis=0, weights=w[idx_other])
        norm_u = float(np.linalg.norm(u_other))
        u_dir = u_other / norm_u if norm_u > 1e-12 else np.eye(q)[0]
        loco_slopes.append(float(u_dir @ Th_w[j]))
        loco_vars_full.append(float(u_dir @ covs_w[j] @ u_dir))
    loco_meta = dl_and_reml_mhksj_1d(np.array(loco_slopes), np.array(loco_vars_full))

    best_clk_name, best_clk_abs, best_clk_meta = "", -1.0, {}
    for j_clk, clk_name in enumerate(metric.clock_names):
        cm = dl_and_reml_mhksj_1d(Th_raw[:, j_clk], SE_raw[:, j_clk] ** 2)
        if abs(cm["estimate"]) > best_clk_abs:
            best_clk_abs = abs(cm["estimate"])
            best_clk_name = clk_name
            best_clk_meta = cm

    return dict(
        n_cohorts=m,
        n_cross_cohort_pairs=int(m * (m - 1) // 2),
        n_samples_total=int(sum(n_samps)),
        n_clocks=q,
        k_eff_whitened_axes=metric.k_eff,
        V_S=vs_est,
        V_S_se=vs_se,
        V_S_ci_low=float(vs_ci_lo),
        V_S_ci_high=float(vs_ci_hi),
        sqrt_V_S=sqrt_vs,
        sqrt_V_S_ub95=sqrt_vs_ub95,
        PC1_meta=pc1_meta,
        LOCO_meta=loco_meta,
        strongest_single_clock=dict(name=best_clk_name, meta=best_clk_meta),
        metric_source=metric_source,
        covariance_methods=covariance_methods,
        cluster_counts=cluster_counts,
        within_cohort_covariances=covs_w,
        inference_scope="held_out_projection",
    )


def candidate_subspace_decomposition(
    cohort_slopes: Sequence[np.ndarray],
    cohort_weights: Sequence[float],
    reference_corr: np.ndarray,
    block_mask: Optional[np.ndarray] = None,
    shrinkage: float = 0.10,
    boot_slopes: Optional[Sequence[np.ndarray]] = None,
    perm_slopes: Optional[Sequence[np.ndarray]] = None,
) -> dict:
    """Decompose candidate-locus cross-fitted U-statistic energy across Mahalanobis,
    effective-dimension (d_eff) block-balanced, and diagonal metrics.

    Parameters
    ----------
    cohort_slopes : Sequence[np.ndarray]
        List of m cohort slope vectors (each of length P, standardized per probe).
    cohort_weights : Sequence[float]
        Precision weights w_m (or equal weights) for the m cohorts.
    reference_corr : np.ndarray
        (P x P) out-of-cohort reference correlation matrix across the P candidate probes.
    block_mask : Optional[np.ndarray]
        Boolean mask of length P identifying a focal genomic block (e.g. a multi-probe DMR).
    shrinkage : float
        Ridge shrinkage parameter gamma for C_reg = (1 - gamma) * C_ref + gamma * I_P.
    boot_slopes : Optional[Sequence[np.ndarray]]
        Optional list of m arrays of shape (n_boot, P) containing cluster-bootstrapped slopes.
    perm_slopes : Optional[Sequence[np.ndarray]]
        Optional list of m arrays of shape (n_perm, P) containing sign-permuted slopes.
    """
    slopes = [np.asarray(d, dtype=np.float64) for d in cohort_slopes]
    w_vec = np.asarray(cohort_weights, dtype=np.float64)
    m = len(slopes)
    if m < 2:
        raise ValueError("At least 2 cohorts are required for cross-cohort U-statistic decomposition.")
    P = len(slopes[0])
    C_ref = np.asarray(reference_corr, dtype=np.float64).copy()
    np.fill_diagonal(C_ref, 1.0)
    C_reg = (1.0 - shrinkage) * C_ref + shrinkage * np.eye(P)
    M_mahal_all = linalg.inv(C_reg)

    def _eval_quad(mask: np.ndarray, M_sub: np.ndarray) -> dict:
        pair_mat = np.zeros((m, m), dtype=np.float64)
        num, den = 0.0, 0.0
        n_b = boot_slopes[0].shape[0] if boot_slopes is not None else 0
        n_p = perm_slopes[0].shape[0] if perm_slopes is not None else 0
        b_u = np.zeros(n_b, dtype=np.float64)
        p_u = np.zeros(n_p, dtype=np.float64)
        for i in range(m):
            di = slopes[i][mask]
            bi = boot_slopes[i][:, mask] @ M_sub if n_b else None
            pi = perm_slopes[i][:, mask] @ M_sub if n_p else None
            for k in range(i + 1, m):
                dk = slopes[k][mask]
                val_ik = float(di @ M_sub @ dk)
                pair_mat[i, k] = pair_mat[k, i] = val_ik
                ww = w_vec[i] * w_vec[k]
                num += ww * val_ik
                if n_b:
                    b_u += ww * np.einsum("bd,bd->b", bi, boot_slopes[k][:, mask])
                if n_p:
                    p_u += ww * np.einsum("bd,bd->b", pi, perm_slopes[k][:, mask])
                den += ww
        est = num / den
        loco_vals = []
        for hold in range(m):
            n_h, d_h = 0.0, 0.0
            for i in range(m):
                if i == hold:
                    continue
                for k in range(i + 1, m):
                    if k == hold:
                        continue
                    ww = w_vec[i] * w_vec[k]
                    n_h += ww * pair_mat[i, k]
                    d_h += ww
            loco_vals.append(n_h / d_h if d_h > 0 else np.nan)
        loco_arr = np.array(loco_vals, dtype=np.float64)
        jk_se = float(np.sqrt((m - 1) / m * np.sum((loco_arr - np.mean(loco_arr)) ** 2))) if m > 2 else np.nan
        res = dict(
            estimate=est,
            jackknife_se=jk_se,
            loco_min=float( np.nanmin(loco_arr) ),
            loco_max=float( np.nanmax(loco_arr) ),
            loco_values=loco_arr,
        )
        if n_b:
            b_u /= den
            res["ci_low"], res["ci_high"] = map(float, np.quantile(b_u, [0.025, 0.975]))
            res["boot_se"] = float(np.std(b_u, ddof=1))
            res["_boot_draws"] = b_u
        if n_p:
            p_u /= den
            res["p_perm_one_sided"] = float((1 + np.sum(p_u >= est)) / (n_p + 1))
            res["_perm_draws"] = p_u
        return res

    all_mask = np.ones(P, dtype=bool)
    mahal_total = _eval_quad(all_mask, M_mahal_all)
    diag_total = _eval_quad(all_mask, np.eye(P))

    out = dict(
        mahalanobis_total={k: v for k, v in mahal_total.items() if not k.startswith("_")},
        diagonal_total={k: v for k, v in diag_total.items() if not k.startswith("_")},
    )

    if block_mask is not None:
        b_mask = np.asarray(block_mask, dtype=bool)
        rest_mask = ~b_mask
        M_mahal_rest = linalg.inv(C_reg[np.ix_(rest_mask, rest_mask)])
        mahal_rest = _eval_quad(rest_mask, M_mahal_rest)
        inc_est = mahal_total["estimate"] - mahal_rest["estimate"]
        inc_loco = mahal_total["loco_values"] - mahal_rest["loco_values"]
        inc_jk_se = float(np.sqrt((m - 1) / m * np.sum((inc_loco - np.mean(inc_loco)) ** 2))) if m > 2 else np.nan
        inc_dict = dict(
            estimate=inc_est,
            jackknife_se=inc_jk_se,
            loco_min=float(np.nanmin(inc_loco)),
            loco_max=float(np.nanmax(inc_loco)),
            share_of_total=(inc_est / mahal_total["estimate"]) if mahal_total["estimate"] > 1e-12 else np.nan,
        )
        if "_boot_draws" in mahal_total:
            inc_b = mahal_total["_boot_draws"] - mahal_rest["_boot_draws"]
            inc_dict["ci_low"], inc_dict["ci_high"] = map(float, np.quantile(inc_b, [0.025, 0.975]))
            inc_dict["boot_se"] = float(np.std(inc_b, ddof=1))
        if "_perm_draws" in mahal_total:
            inc_p = mahal_total["_perm_draws"] - mahal_rest["_perm_draws"]
            inc_dict["p_perm_one_sided"] = float((1 + np.sum(inc_p >= inc_est)) / (len(inc_p) + 1))

        ev_blk = linalg.eigvalsh(C_ref[np.ix_(b_mask, b_mask)])
        d_eff_blk = float((np.sum(ev_blk) ** 2) / np.sum(ev_blk ** 2))
        w_deff = np.ones(P, dtype=np.float64)
        w_deff[b_mask] = d_eff_blk / float(b_mask.sum())
        deff_total = _eval_quad(all_mask, np.diag(w_deff))
        deff_blk = _eval_quad(b_mask, np.diag(w_deff[b_mask]))
        diag_blk = _eval_quad(b_mask, np.eye(int(b_mask.sum())))

        out.update(
            d_eff_block=d_eff_blk,
            mahalanobis_block_incremental=inc_dict,
            mahalanobis_rest={k: v for k, v in mahal_rest.items() if not k.startswith("_")},
            deff_balanced_block={
                **{k: v for k, v in deff_blk.items() if not k.startswith("_")},
                "share_of_total": (deff_blk["estimate"] / deff_total["estimate"]) if deff_total["estimate"] > 1e-12 else np.nan,
            },
            diagonal_block={
                **{k: v for k, v in diag_blk.items() if not k.startswith("_")},
                "share_of_total": (diag_blk["estimate"] / diag_total["estimate"]) if diag_total["estimate"] > 1e-12 else np.nan,
            },
        )
    return out
