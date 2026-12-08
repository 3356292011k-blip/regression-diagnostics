"""蒙特卡洛模拟实验：验证异方差下的 CI 覆盖率失真、HC3 修复效果、BP 检验校准与 VIF 方差膨胀。"""
import numpy as np
import pandas as pd

from src.ols_diagnostics import (
    add_intercept,
    breusch_pagan_test,
    fit_ols,
    hc_robust_se,
    t_critical,
)


def simulate_hc3_and_bp(n=120, n_rep=800, seed=42):
    """对比同方差与异方差 DGP 下普通 OLS 与 HC3 稳健标准误的 95% CI 覆盖率及 BP 检验拒绝率。"""
    rng = np.random.default_rng(seed)
    beta_true = np.array([1.0, 2.0, -1.0])
    t_crit = t_critical(n - 3, alpha=0.05)
    rows = []

    for regime in ["同方差 (Homoscedastic)", "异方差 (Heteroscedastic)"]:
        cov_ols = 0
        cov_hc3 = 0
        bp_reject = 0
        se_ols_list = []
        se_hc3_list = []
        beta1_list = []

        for _ in range(n_rep):
            x1 = rng.normal(0.0, 1.0, size=n)
            x2 = rng.normal(0.0, 1.0, size=n)
            X = add_intercept(np.column_stack([x1, x2]))
            if regime.startswith("同方差"):
                sigma_i = np.ones(n)
            else:
                sigma_i = 0.2 + 1.5 * (x1 ** 2)
            eps = rng.normal(0.0, sigma_i)
            y = X @ beta_true + eps

            ols = fit_ols(X, y)
            b1 = float(ols["beta"][1])
            s_ols = float(ols["se"][1])
            s_hc3 = float(hc_robust_se(ols, kind="HC3")[1])
            bp = breusch_pagan_test(ols)

            beta1_list.append(b1)
            se_ols_list.append(s_ols)
            se_hc3_list.append(s_hc3)
            if abs(b1 - beta_true[1]) <= t_crit * s_ols:
                cov_ols += 1
            if abs(b1 - beta_true[1]) <= t_crit * s_hc3:
                cov_hc3 += 1
            if bp["p_value"] < 0.05:
                bp_reject += 1

        rows.append({
            "regime": regime,
            "n": n,
            "replications": n_rep,
            "true_sd_beta1": float(np.std(beta1_list, ddof=1)),
            "mean_se_ols": float(np.mean(se_ols_list)),
            "mean_se_hc3": float(np.mean(se_hc3_list)),
            "ci95_coverage_ols": cov_ols / n_rep,
            "ci95_coverage_hc3": cov_hc3 / n_rep,
            "bp_reject_rate_05": bp_reject / n_rep,
        })
    return pd.DataFrame(rows)


def simulate_vif_inflation(n=150, n_rep=400, seed=42):
    """验证相关系数 rho 升高时，OLS 系数经验标准差与理论 VIF 倍增公式的一致性。"""
    rng = np.random.default_rng(seed)
    rhos = [0.0, 0.5, 0.8, 0.9, 0.95]
    sigma = 1.0
    rows = []
    for rho in rhos:
        beta1_hats = []
        for _ in range(n_rep):
            z1 = rng.normal(0.0, 1.0, size=n)
            z2 = rng.normal(0.0, 1.0, size=n)
            x1 = z1
            x2 = rho * z1 + np.sqrt(1.0 - rho ** 2) * z2
            X = add_intercept(np.column_stack([x1, x2]))
            y = 1.0 + 2.0 * x1 - 1.5 * x2 + rng.normal(0.0, sigma, size=n)
            ols = fit_ols(X, y)
            beta1_hats.append(float(ols["beta"][1]))
        theoretical_vif = 1.0 / (1.0 - rho ** 2)
        theoretical_sd = math_sqrt_vif(theoretical_vif, sigma, n)
        rows.append({
            "rho": rho,
            "theoretical_vif": theoretical_vif,
            "empirical_sd_beta1": float(np.std(beta1_hats, ddof=1)),
            "theoretical_sd_beta1": theoretical_sd,
        })
    return pd.DataFrame(rows)


def math_sqrt_vif(vif, sigma, n):
    return float(np.sqrt(vif) * sigma / np.sqrt(n - 1))
