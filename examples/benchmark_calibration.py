"""Monte Carlo calibration benchmark (500 replicates) for EVG estimators under null and weak signals."""

from __future__ import annotations
import numpy as np

from evg import FactorMetric, crossfit_engine, family_split, make_piece, total_information


def run_calibration(n_rep: int = 500, n_samples: int = 240, p_loci: int = 40, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    families = np.repeat(np.arange(n_samples // 2), 2)

    # Independent fixed reference metric
    Y_ref = rng.normal(size=(400, p_loci))
    sigma_ref = Y_ref.std(axis=0, ddof=1)
    metric = FactorMetric(sigma_ref)

    naive_null, cf_null, p_null = [], [], []
    cf_alt, cov_alt = [], []

    beta_weak = np.zeros(p_loci)
    beta_weak[:4] = 0.15
    true_v_weak = float(np.sum((beta_weak / sigma_ref) ** 2))

    for r in range(n_rep):
        x = rng.normal(size=n_samples)
        Z = rng.normal(size=(n_samples, 2))
        fam_effect = np.repeat(rng.normal(scale=0.3, size=n_samples // 2), 2)[:, None] * rng.normal(scale=0.5, size=(1, p_loci))
        noise = fam_effect + rng.normal(scale=0.9, size=(n_samples, p_loci))
        scale_true = np.sqrt(0.3 ** 2 * 0.5 ** 2 + 0.9 ** 2)
        noise = noise / scale_true * sigma_ref[None, :]

        # 1. Sharp null
        splits_0 = family_split("Null", noise, x, Z, families, n_splits=2, seed=r)
        p_full = make_piece("Full", noise, x, Z, clusters=families)
        naive_null.append(float(np.sum((p_full.delta() / sigma_ref) ** 2)))
        eng_0 = crossfit_engine(splits_0, metric, n_draw=100, mode="permutation", seed=r)
        res_0 = total_information(eng_0)
        cf_null.append(res_0["estimate"])
        p_null.append(res_0["p_perm_one_sided"])

        # 2. Weak localized signal
        Y_w = noise + np.outer(x, beta_weak)
        splits_w = family_split("Weak", Y_w, x, Z, families, n_splits=2, seed=r + 10000)
        eng_w = crossfit_engine(splits_w, metric, n_draw=100, mode="bootstrap", seed=r + 10000)
        res_w = total_information(eng_w)
        cf_alt.append(res_w["estimate"])
        cov_alt.append(res_w["ci_low"] <= true_v_weak <= res_w["ci_high"])

    naive_arr = np.array(naive_null)
    cf0_arr = np.array(cf_null)
    p0_arr = np.array(p_null)
    cfw_arr = np.array(cf_alt)
    cov_arr = np.array(cov_alt, dtype=float)

    summary = dict(
        n_replicates=n_rep,
        null_true_energy=0.0,
        naive_null_mean=float(naive_arr.mean()),
        naive_null_mc_se=float(naive_arr.std(ddof=1) / np.sqrt(n_rep)),
        crossfit_null_mean=float(cf0_arr.mean()),
        crossfit_null_mc_se=float(cf0_arr.std(ddof=1) / np.sqrt(n_rep)),
        null_type1_error_alpha05=float(np.mean(p0_arr <= 0.05)),
        weak_true_energy=true_v_weak,
        weak_crossfit_mean=float(cfw_arr.mean()),
        weak_crossfit_mc_se=float(cfw_arr.std(ddof=1) / np.sqrt(n_rep)),
        weak_ci95_coverage=float(cov_arr.mean()),
    )
    return summary


if __name__ == "__main__":
    res = run_calibration(n_rep=500)
    print("EVG Monte Carlo Statistical Calibration (500 Replicates)")
    print("-" * 60)
    print(f"Null True Energy        : {res['null_true_energy']:.4f}")
    print(f"Naive Plug-in Mean (SE) : {res['naive_null_mean']:+.4f} ({res['naive_null_mc_se']:.4f})")
    print(f"Cross-Fitted Mean (SE)  : {res['crossfit_null_mean']:+.4f} ({res['crossfit_null_mc_se']:.4f})")
    print(f"Type I Error (alpha=5%) : {res['null_type1_error_alpha05']:.3f}")
    print("-" * 60)
    print(f"Weak Signal True Energy : {res['weak_true_energy']:.4f}")
    print(f"Cross-Fitted Mean (SE)  : {res['weak_crossfit_mean']:+.4f} ({res['weak_crossfit_mc_se']:.4f})")
    print(f"Bootstrap 95% Coverage  : {res['weak_ci95_coverage']:.3f}")
