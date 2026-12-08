"""生成回归诊断、修复对比与蒙特卡洛模拟高清静态图（英文轴标签避免字体差异）。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#fbfcfe",
        "axes.facecolor": "#fbfcfe",
    })


def _normal_quantiles(n):
    """Blom 近似标准正态理论分位数（无需 scipy）。"""
    p = (np.arange(1, n + 1) - 0.375) / (n + 0.25)
    # Beasley-Springer-Moro 近似逆正态 CDF
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    q = np.empty_like(p)
    low = p < plow
    high = p > phigh
    mid = ~low & ~high
    if np.any(low):
        r = np.sqrt(-2.0 * np.log(p[low]))
        q[low] = (((((c[0]*r+c[1])*r+c[2])*r+c[3])*r+c[4])*r+c[5]) / ((((d[0]*r+d[1])*r+d[2])*r+d[3])*r+1.0)
    if np.any(high):
        r = np.sqrt(-2.0 * np.log(1.0 - p[high]))
        q[high] = -(((((c[0]*r+c[1])*r+c[2])*r+c[3])*r+c[4])*r+c[5]) / ((((d[0]*r+d[1])*r+d[2])*r+d[3])*r+1.0)
    if np.any(mid):
        z = p[mid] - 0.5
        r = z * z
        q[mid] = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*z / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    return q


def save_diagnostic_4panel(ols_res, influence_df, destination):
    """经典四合一 OLS 诊断图。"""
    _style()
    destination.mkdir(parents=True, exist_ok=True)
    fitted = ols_res["fitted"]
    resid = ols_res["resid"]
    stud = influence_df["internal_studentized"].to_numpy()
    lev = influence_df["leverage"].to_numpy()
    cooks = influence_df["cooks_d"].to_numpy()
    n = ols_res["n"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), layout="constrained")

    # 1. Residuals vs Fitted
    axes[0, 0].scatter(fitted, resid, alpha=0.65, s=22, color="#1c6e75", edgecolors="none")
    axes[0, 0].axhline(0, color="#d57a36", linestyle="--", linewidth=1.3)
    axes[0, 0].set(xlabel="Fitted MPG", ylabel="Residuals", title="1. Residuals vs Fitted (Nonlinearity & Variance)")
    axes[0, 0].grid(alpha=0.18)

    # 2. Normal Q-Q
    order = np.argsort(stud)
    theo_q = _normal_quantiles(n)
    axes[0, 1].scatter(theo_q, stud[order], alpha=0.65, s=22, color="#1c6e75", edgecolors="none")
    axes[0, 1].plot([-3, 3], [-3, 3], color="#d57a36", linestyle="--", linewidth=1.3)
    axes[0, 1].set(xlabel="Theoretical Quantiles N(0,1)", ylabel="Standardized Residuals",
                   title="2. Normal Q-Q Plot (Normality & Heavy Tails)")
    axes[0, 1].grid(alpha=0.18)

    # 3. Scale-Location
    sqrt_abs = np.sqrt(np.abs(stud))
    axes[1, 0].scatter(fitted, sqrt_abs, alpha=0.65, s=22, color="#1c6e75", edgecolors="none")
    axes[1, 0].set(xlabel="Fitted MPG", ylabel="sqrt(|Standardized Residuals|)",
                   title="3. Scale-Location (Heteroscedasticity Check)")
    axes[1, 0].grid(alpha=0.18)

    # 4. Residuals vs Leverage
    top_idx = np.argsort(-cooks)[:3]
    axes[1, 1].scatter(lev, stud, alpha=0.65, s=22, color="#1c6e75", edgecolors="none")
    axes[1, 1].scatter(lev[top_idx], stud[top_idx], s=48, color="#d57a36", zorder=4, label="Top-3 Cook's D")
    for idx in top_idx:
        axes[1, 1].annotate(f"#{idx}", (lev[idx], stud[idx]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    axes[1, 1].axhline(0, color="#94a3b8", linestyle=":", linewidth=1.0)
    axes[1, 1].axvline(2.0 * ols_res["p"] / n, color="#d57a36", linestyle="--", linewidth=1.1,
                       label=f"2p/n = {2.0*ols_res['p']/n:.3f}")
    axes[1, 1].set(xlabel="Leverage (h_ii)", ylabel="Standardized Residuals",
                   title="4. Residuals vs Leverage (Influential Points)")
    axes[1, 1].legend(frameon=False, fontsize=8.5)
    axes[1, 1].grid(alpha=0.18)

    fig.supxlabel("Baseline OLS on UCI Auto MPG: clear U-shaped curvature, funnel heteroscedasticity, and right-skewed tails.", fontsize=9)
    fig.savefig(destination / "diagnostic_4panel.png", dpi=160)
    plt.close(fig)


def save_remediation_chart(base_ols, fixed_ols, cv_comp, destination):
    """对比修复前后的残差分布与 10 折交叉验证误差。"""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), layout="constrained")

    axes[0].scatter(base_ols["fitted"], base_ols["resid"], alpha=0.6, s=20, color="#8a9aa9")
    axes[0].axhline(0, color="#d57a36", linestyle="--", linewidth=1.2)
    axes[0].set(xlabel="Fitted MPG (Baseline OLS)", ylabel="Residuals (MPG)", title="Before: Raw OLS Residuals")
    axes[0].grid(alpha=0.18)

    axes[1].scatter(fixed_ols["fitted"], fixed_ols["resid"], alpha=0.6, s=20, color="#1c6e75")
    axes[1].axhline(0, color="#d57a36", linestyle="--", linewidth=1.2)
    axes[1].set(xlabel="Fitted log(MPG) (Remediated)", ylabel="Residuals (log scale)", title="After: Log-MPG + Reduced VIF")
    axes[1].grid(alpha=0.18)

    x = np.arange(len(cv_comp))
    w = 0.36
    b1 = axes[2].bar(x - w/2, cv_comp["cv_rmse"], width=w, color="#1c6e75", label="10-fold CV RMSE")
    b2 = axes[2].bar(x + w/2, cv_comp["cv_mae"], width=w, color="#d57a36", label="10-fold CV MAE")
    axes[2].bar_label(b1, fmt="%.2f", fontsize=8, padding=2)
    axes[2].bar_label(b2, fmt="%.2f", fontsize=8, padding=2)
    axes[2].set_xticks(x, cv_comp["short_name"])
    axes[2].set(ylabel="Out-of-sample error (MPG)", title="10-Fold CV Error (Original MPG Scale)")
    axes[2].set_ylim(0, max(cv_comp["cv_rmse"]) * 1.22)
    axes[2].legend(frameon=False, fontsize=8.5)
    axes[2].grid(axis="y", alpha=0.18)

    fig.savefig(destination / "remediation_comparison.png", dpi=160)
    plt.close(fig)


def save_vif_and_sensitivity_chart(vif_before, vif_after, sens_df, destination):
    """展示共线性剔除前后的 VIF 变化与强影响点剔除后的系数敏感性。"""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

    merged = vif_before.merge(vif_after, on="feature", how="left", suffixes=("_before", "_after"))
    y = np.arange(len(merged))
    h = 0.36
    axes[0].barh(y - h/2, merged["vif_before"], height=h, color="#8a9aa9", label="Baseline (with displacement)")
    vals_after = merged["vif_after"].fillna(0.0)
    axes[0].barh(y + h/2, vals_after, height=h, color="#1c6e75", label="After dropping displacement")
    axes[0].axvline(10.0, color="#d57a36", linestyle="--", linewidth=1.2, label="VIF = 10 threshold")
    axes[0].set_yticks(y, merged["feature"])
    axes[0].invert_yaxis()
    axes[0].set(xlabel="Variance Inflation Factor (VIF)", title="Multicollinearity Reduction (VIF)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    axes[0].grid(axis="x", alpha=0.18)

    sy = np.arange(len(sens_df))
    axes[1].barh(sy, sens_df["pct_change"], color=["#d57a36" if abs(v) > 10 else "#1c6e75" for v in sens_df["pct_change"]])
    axes[1].axvline(0, color="#64748b", linewidth=1.0)
    axes[1].set_yticks(sy, sens_df["feature"])
    axes[1].invert_yaxis()
    axes[1].set(xlabel="Coefficient % change after dropping Cook's D > 4/n",
                title="Sensitivity to Influential Observations")
    axes[1].grid(axis="x", alpha=0.18)

    fig.savefig(destination / "vif_and_sensitivity.png", dpi=160)
    plt.close(fig)


def save_monte_carlo_chart(mc_hc3, mc_vif, destination):
    """蒙特卡洛模拟结果图：CI 覆盖率对比与 VIF 方差膨胀验证。"""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")

    labels = ["Homoscedastic", "Heteroscedastic"]
    x = np.arange(len(labels))
    w = 0.34
    b1 = axes[0].bar(x - w/2, mc_hc3["ci95_coverage_ols"] * 100, width=w, color="#8a9aa9", label="Classical OLS SE")
    b2 = axes[0].bar(x + w/2, mc_hc3["ci95_coverage_hc3"] * 100, width=w, color="#1c6e75", label="HC3 Sandwich SE")
    axes[0].axhline(95.0, color="#d57a36", linestyle="--", linewidth=1.3, label="Nominal 95%")
    axes[0].bar_label(b1, fmt="%.1f%%", fontsize=8.5, padding=2)
    axes[0].bar_label(b2, fmt="%.1f%%", fontsize=8.5, padding=2)
    axes[0].set_xticks(x, labels)
    axes[0].set(ylabel="Empirical 95% CI coverage (%)", ylim=(60, 103),
                title="Monte Carlo (800 reps): 95% CI Coverage")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    axes[0].grid(axis="y", alpha=0.18)

    axes[1].plot(mc_vif["rho"], mc_vif["theoretical_sd_beta1"], color="#d57a36", linestyle="--",
                 linewidth=2.0, label="Theoretical sqrt(VIF) * sigma / sqrt(n-1)")
    axes[1].plot(mc_vif["rho"], mc_vif["empirical_sd_beta1"], color="#1c6e75", marker="o",
                 linewidth=1.8, label="Empirical SD(beta_1) (400 reps)")
    axes[1].set(xlabel="Predictor correlation rho = Corr(x1, x2)", ylabel="Standard deviation of beta_1_hat",
                title="Multicollinearity Variance Inflation Verification")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(alpha=0.18)

    fig.savefig(destination / "monte_carlo_coverage.png", dpi=160)
    plt.close(fig)
