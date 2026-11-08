"""Missing-probe covariance-coherence slope bias and Schur conditional innovation loss."""
from __future__ import annotations

import numpy as np
from scipy import linalg

from .core import FactorMetric


def predicted_reconstruction_bias(
    w: np.ndarray,
    delta: np.ndarray,
    metric: FactorMetric,
    missing: np.ndarray,
) -> dict:
    """Compute exact missing-probe conditional-mean reconstruction bias and Schur information loss.

    For conditional-mean (ridge/factor) missing-probe reconstruction under reference
    covariance ``Sigma = D_s (F F' + D) D_s``, the missing-probe innovation vector in
    standardized coordinates (``beta = D_s z``) is:
        ``r_{z,M} = d_{z,M} - F_M K_O^{-1} F_O' D_O^{-1} d_{z,O}``,   where ``K_O = I_r + F_O' D_O^{-1} F_O``.
    The exact exposure-slope bias of the reconstructed score is:
        ``bias = - w_{z,M}' r_{z,M}``,
    and the conditional missing-probe information loss is:
        ``Delta I_{M|O} = I_total - I_O = r_{z,M}' Sigma_{z,M|O}^{-1} r_{z,M}``,
    yielding the Cauchy-Schwarz upper bound ``|bias| <= sqrt(v_{M|O} * Delta I_{M|O})``.
    """
    missing = np.asarray(missing, bool)
    obs = ~missing
    s, F, D = metric.s, metric.F, metric.D
    dz = delta / s
    wz = w * s
    dO = dz[obs]
    dM = dz[missing]
    wM = wz[missing]
    FO = F[obs]
    FM = F[missing]
    DO = D[obs]
    DM = D[missing]

    if F.shape[1]:
        KO = np.eye(F.shape[1]) + FO.T @ (FO / DO[:, None])
        KO_c = linalg.cho_factor(KO)
        post_f = linalg.cho_solve(KO_c, FO.T @ (dO / DO))
        pred_M = FM @ post_f
        fw_M = FM.T @ wM
        v_M_given_O = float((wM * DM) @ wM + fw_M @ linalg.cho_solve(KO_c, fw_M))
        f_all = F.T @ (dz / D)
        I_total = float((dz / D) @ dz - f_all @ linalg.cho_solve(metric.Kc, f_all))
        f_O = FO.T @ (dO / DO)
        I_obs = float((dO / DO) @ dO - f_O @ linalg.cho_solve(KO_c, f_O))
    else:
        pred_M = np.zeros(missing.sum())
        v_M_given_O = float((wM * DM) @ wM)
        I_total = float((dz / D) @ dz)
        I_obs = float((dO / DO) @ dO)

    resid_M = dM - pred_M
    if F.shape[1]:
        fr_M = FM.T @ (resid_M / DM)
        delta_I_M_given_O = float((resid_M / DM) @ resid_M - fr_M @ linalg.cho_solve(metric.Kc, fr_M))
    else:
        delta_I_M_given_O = float((resid_M / DM) @ resid_M)

    delta_I_M_given_O = max(0.0, delta_I_M_given_O)
    v_M_given_O = max(0.0, v_M_given_O)
    cs_upper_bound = float(np.sqrt(v_M_given_O * delta_I_M_given_O))

    bias = -float(wM @ resid_M)
    full = float(wz @ dz)
    dm_norm_sq = float(dM @ dM)
    coherent_frac = float(1.0 - (resid_M @ resid_M) / dm_norm_sq) if dm_norm_sq > 1e-15 else np.nan
    info_ret_frac = float(I_obs / I_total) if I_total > 1e-15 else np.nan

    return dict(
        true_slope=full,
        predicted_slope=full + bias,
        predicted_bias=bias,
        coherent_fraction=coherent_frac,
        I_total=I_total,
        I_obs=I_obs,
        delta_I_M_given_O=delta_I_M_given_O,
        info_retained_fraction=info_ret_frac,
        v_M_given_O=v_M_given_O,
        schur_cs_bias_bound=cs_upper_bound,
    )
