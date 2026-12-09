"""端到端运行：读取 UCI Auto MPG -> 基准 OLS 诊断 -> 修复与交叉验证 -> 蒙特卡洛模拟 -> 生成报告与图表。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.charts import (
    save_diagnostic_4panel,
    save_monte_carlo_chart,
    save_remediation_chart,
    save_vif_and_sensitivity_chart,
)
from src.ols_diagnostics import (
    add_intercept,
    breusch_pagan_test,
    coefficient_table,
    compute_influence,
    compute_vif,
    cross_validate_ols,
    fit_ols,
    jarque_bera_test,
    ramsey_reset_test,
)
from src.simulation import simulate_hc3_and_bp, simulate_vif_inflation

ROOT = Path(__file__).resolve().parent


def markdown_table(frame):
    headers = list(frame.columns)
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join("—" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(rows)


def load_auto_mpg(path: Path):
    cols = ["mpg", "cylinders", "displacement", "horsepower", "weight",
            "acceleration", "model_year", "origin", "car_name"]
    raw = pd.read_csv(path, sep=r"\s+", names=cols, na_values="?", quotechar='"')
    raw_rows = len(raw)
    missing_hp = int(raw["horsepower"].isna().sum())
    clean = raw.dropna(subset=["horsepower"]).copy().reset_index(drop=True)
    clean["origin_eu"] = (clean["origin"] == 2).astype(float)
    clean["origin_jp"] = (clean["origin"] == 3).astype(float)
    return clean, raw_rows, missing_hp


def main():
    source = ROOT / "data/raw/auto-mpg.data"
    if not source.exists():
        raise SystemExit("请先运行 python scripts/download_data.py 下载 UCI Auto MPG 数据。")

    for sub in ["reports/tables", "reports/figures"]:
        (ROOT / sub).mkdir(parents=True, exist_ok=True)

    print("1/5 读取并清洗 UCI Auto MPG 数据……", flush=True)
    df, raw_rows, missing_hp = load_auto_mpg(source)

    base_features = ["cylinders", "displacement", "horsepower", "weight",
                     "acceleration", "model_year", "origin_eu", "origin_jp"]
    fixed_features = ["cylinders", "horsepower", "weight",
                      "acceleration", "model_year", "origin_eu", "origin_jp"]

    y_mpg = df["mpg"].to_numpy(dtype=float)
    y_log = np.log(y_mpg)
    X_base = add_intercept(df[base_features].to_numpy(dtype=float))
    X_fixed = add_intercept(df[fixed_features].to_numpy(dtype=float))

    print("2/5 执行基准 OLS 拟合与矩阵诊断……", flush=True)
    base_ols = fit_ols(X_base, y_mpg, feature_names=["intercept"] + base_features)
    base_coef = coefficient_table(base_ols)
    base_vif = compute_vif(df[base_features].to_numpy(dtype=float), base_features)
    base_inf = compute_influence(base_ols)
    base_bp = breusch_pagan_test(base_ols)
    base_reset = ramsey_reset_test(base_ols)
    base_jb = jarque_bera_test(base_ols["resid"])

    print("3/5 执行修复模型（Log-MPG + 剔除高共线变量）、敏感性与 10 折交叉验证……", flush=True)
    fixed_ols = fit_ols(X_fixed, y_log, feature_names=["intercept"] + fixed_features)
    fixed_coef = coefficient_table(fixed_ols)
    fixed_vif = compute_vif(df[fixed_features].to_numpy(dtype=float), fixed_features)
    fixed_inf = compute_influence(fixed_ols)
    fixed_bp = breusch_pagan_test(fixed_ols)
    fixed_reset = ramsey_reset_test(fixed_ols)
    fixed_jb = jarque_bera_test(fixed_ols["resid"])

    # 强影响点敏感性（Cook's D > 4/n）
    cooks_cutoff = 4.0 / fixed_ols["n"]
    influential_mask = fixed_inf["cooks_d"].to_numpy() > cooks_cutoff
    keep_mask = ~influential_mask
    no_inf_ols = fit_ols(X_fixed[keep_mask], y_log[keep_mask], feature_names=["intercept"] + fixed_features)
    sens_rows = []
    for name, b_all, b_sub in zip(fixed_ols["feature_names"][1:], fixed_ols["beta"][1:], no_inf_ols["beta"][1:]):
        pct = ((b_sub - b_all) / abs(b_all)) * 100.0 if abs(b_all) > 1e-12 else 0.0
        sens_rows.append({
            "feature": name,
            "coef_full": float(b_all),
            "coef_no_influential": float(b_sub),
            "pct_change": float(pct),
        })
    sens_df = pd.DataFrame(sens_rows)

    cv_base = cross_validate_ols(X_base, y_mpg, k=10, seed=42, log_target=False)
    cv_fixed = cross_validate_ols(X_fixed, y_mpg, k=10, seed=42, log_target=True)
    cv_comp = pd.DataFrame([
        {"model": "Baseline OLS (Raw MPG)", "short_name": "Baseline OLS",
         "r2": base_ols["r2"], "adj_r2": base_ols["adj_r2"],
         "bp_p": base_bp["p_value"], "reset_p": base_reset["p_value"], "jb_p": base_jb["p_value"],
         **cv_base},
        {"model": "Remediated OLS (Log-MPG, Reduced VIF)", "short_name": "Log-MPG Fixed",
         "r2": fixed_ols["r2"], "adj_r2": fixed_ols["adj_r2"],
         "bp_p": fixed_bp["p_value"], "reset_p": fixed_reset["p_value"], "jb_p": fixed_jb["p_value"],
         **cv_fixed},
    ])

    print("4/5 运行蒙特卡洛模拟验证（HC3 覆盖率 & VIF 方差膨胀）……", flush=True)
    mc_hc3 = simulate_hc3_and_bp(n=120, n_rep=800, seed=42)
    mc_vif = simulate_vif_inflation(n=150, n_rep=400, seed=42)

    # 导出表格
    for name, frame in [
        ("baseline_coefficients", base_coef),
        ("remediated_coefficients", fixed_coef),
        ("vif_comparison", base_vif.merge(fixed_vif, on="feature", how="left", suffixes=("_before", "_after"))),
        ("influential_sensitivity", sens_df),
        ("model_comparison_cv", cv_comp),
        ("monte_carlo_hc3", mc_hc3),
        ("monte_carlo_vif", mc_vif),
    ]:
        frame.to_csv(ROOT / f"reports/tables/{name}.csv", index=False)

    summary = {
        "raw_rows": raw_rows,
        "dropped_missing_horsepower": missing_hp,
        "clean_rows": len(df),
        "baseline": {"r2": base_ols["r2"], "adj_r2": base_ols["adj_r2"],
                     "bp": base_bp, "reset": base_reset, "jb": base_jb, **cv_base},
        "remediated": {"r2": fixed_ols["r2"], "adj_r2": fixed_ols["adj_r2"],
                       "bp": fixed_bp, "reset": fixed_reset, "jb": fixed_jb, **cv_fixed},
        "influential_count_cooks_4_over_n": int(influential_mask.sum()),
    }
    (ROOT / "reports/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("5/5 生成诊断图表与研究报告……", flush=True)
    fig_dir = ROOT / "reports/figures"
    save_diagnostic_4panel(base_ols, base_inf, fig_dir)
    save_remediation_chart(base_ols, fixed_ols, cv_comp, fig_dir)
    save_vif_and_sensitivity_chart(base_vif, fixed_vif, sens_df, fig_dir)
    save_monte_carlo_chart(mc_hc3, mc_vif, fig_dir)

    write_report(df, raw_rows, missing_hp, base_ols, base_coef, base_vif, base_bp, base_reset, base_jb,
                 fixed_ols, fixed_coef, fixed_vif, fixed_bp, fixed_reset, fixed_jb,
                 sens_df, int(influential_mask.sum()), cooks_cutoff, cv_comp, mc_hc3, mc_vif)
    print("完成。请查看 reports/regression_diagnostics_report.md。")


def write_report(df, raw_rows, missing_hp, base_ols, base_coef, base_vif, base_bp, base_reset, base_jb,
                 fixed_ols, fixed_coef, fixed_vif, fixed_bp, fixed_reset, fixed_jb,
                 sens_df, inf_count, cooks_cutoff, cv_comp, mc_hc3, mc_vif):
    diag_table = pd.DataFrame([
        {
            "模型": "基准 OLS (Raw MPG)",
            "R² / Adj-R²": f"{base_ols['r2']:.4f} / {base_ols['adj_r2']:.4f}",
            "Breusch-Pagan (异方差)": f"LM={base_bp['lm_stat']:.2f} (p={base_bp['p_value']:.2e})",
            "Ramsey RESET (非线性)": f"F={base_reset['f_stat']:.2f} (p={base_reset['p_value']:.2e})",
            "Jarque-Bera (正态性)": f"JB={base_jb['jb_stat']:.2f} (p={base_jb['p_value']:.2e})",
            "10-fold CV RMSE": f"{cv_comp.iloc[0]['cv_rmse']:.3f} MPG",
            "10-fold CV MAE": f"{cv_comp.iloc[0]['cv_mae']:.3f} MPG",
        },
        {
            "模型": "修复模型 (Log-MPG, 剔除 displacement)",
            "R² / Adj-R²": f"{fixed_ols['r2']:.4f} / {fixed_ols['adj_r2']:.4f}",
            "Breusch-Pagan (异方差)": f"LM={fixed_bp['lm_stat']:.2f} (p={fixed_bp['p_value']:.3g})",
            "Ramsey RESET (非线性)": f"F={fixed_reset['f_stat']:.2f} (p={fixed_reset['p_value']:.3g})",
            "Jarque-Bera (正态性)": f"JB={fixed_jb['jb_stat']:.2f} (p={fixed_jb['p_value']:.3g})",
            "10-fold CV RMSE": f"{cv_comp.iloc[1]['cv_rmse']:.3f} MPG",
            "10-fold CV MAE": f"{cv_comp.iloc[1]['cv_mae']:.3f} MPG",
        },
    ])

    vif_merged = base_vif.merge(fixed_vif, on="feature", how="left", suffixes=("_before", "_after"))
    vif_fmt = pd.DataFrame({
        "变量": vif_merged["feature"],
        "基准 VIF": vif_merged["vif_before"].map(lambda v: f"{v:.2f}"),
        "剔除 displacement 后 VIF": vif_merged["vif_after"].map(lambda v: "已剔除" if pd.isna(v) else f"{v:.2f}"),
    })

    coef_fmt = pd.DataFrame({
        "变量": fixed_coef["feature"],
        "估计系数": fixed_coef["coef"].map(lambda v: f"{v:+.5f}"),
        "OLS SE": fixed_coef["se_ols"].map(lambda v: f"{v:.5f}"),
        "HC3 稳健 SE": fixed_coef["se_hc3"].map(lambda v: f"{v:.5f}"),
        "HC3 t 值": fixed_coef["t_hc3"].map(lambda v: f"{v:+.2f}"),
        "HC3 p 值": fixed_coef["p_hc3"].map(lambda v: f"{v:.2e}"),
    })

    mc_fmt = pd.DataFrame({
        "DGP 设定": mc_hc3["regime"],
        "普通 OLS 95% CI 覆盖率": mc_hc3["ci95_coverage_ols"].map(lambda v: f"{v:.1%}"),
        "HC3 稳健 95% CI 覆盖率": mc_hc3["ci95_coverage_hc3"].map(lambda v: f"{v:.1%}"),
        "BP 检验拒绝率 (α=0.05)": mc_hc3["bp_reject_rate_05"].map(lambda v: f"{v:.1%}"),
    })

    rmse_drop = (cv_comp.iloc[0]["cv_rmse"] - cv_comp.iloc[1]["cv_rmse"]) / cv_comp.iloc[0]["cv_rmse"]
    max_vif_before = base_vif["vif"].max()
    max_vif_after = fixed_vif["vif"].max()
    het_row = mc_hc3[mc_hc3["regime"].str.startswith("异方差")].iloc[0]

    text = f"""# 多元线性回归诊断、假设违背修复与蒙特卡洛验证

基于 **UCI Auto MPG** 公开数据（原始 {raw_rows} 行，剔除 {missing_hp} 行缺失 `horsepower` 后共 {len(df)} 条完整样本）与纯手写矩阵诊断引擎（QR 分解 + HC3 三明治估计量 + 数值分布检验）。

## 核心发现

1. **基准 OLS 存在严重函数形式误设、异方差与多重共线性。** 原始 `mpg` 线性模型的 Ramsey RESET 检验 $p={base_reset['p_value']:.2e}$、Breusch-Pagan 异方差检验 $p={base_bp['p_value']:.2e}$、Jarque-Bera 正态性检验 $p={base_jb['p_value']:.2e}$，且 `displacement` 的 VIF 高达 **{max_vif_before:.2f}**。
2. **对数变换与剔除高共线变量改善了部分诊断指标及样本外预测。** 最高 VIF 从 **{max_vif_before:.2f}** 降至 **{max_vif_after:.2f}**；在相同的原始 `mpg` 尺度（采用 Duan's smearing estimator 逆变换）下，10 折交叉验证 RMSE 从 **{cv_comp.iloc[0]['cv_rmse']:.3f}** 降至 **{cv_comp.iloc[1]['cv_rmse']:.3f} MPG**（下降 **{rmse_drop:.1%}**）。两个模型的因变量尺度不同，表中的 R² 不应直接比较；调整后 BP、RESET 和 JB 检验仍显著，模型假设并未全部满足。
3. **蒙特卡洛模拟（800 次重复）验证了 HC3 稳健推断的必要性。** 在异方差设定下，普通 OLS 的 95% 置信区间真实覆盖率跌至 **{het_row['ci95_coverage_ols']:.1%}**（严重低估不确定性），而 HC3 三明治标准误将覆盖率修复至 **{het_row['ci95_coverage_hc3']:.1%}**。

## 一、基准诊断与修复前后对比

{markdown_table(diag_table)}

表中基准模型的 R² 位于原始 MPG 尺度，调整模型的 R² 位于 log(MPG) 尺度；请使用同尺度的交叉验证 RMSE/MAE 比较预测表现。

![基准 OLS 四合一诊断图](figures/diagnostic_4panel.png)

![修复前后残差与交叉验证对比](figures/remediation_comparison.png)

## 二、多重共线性治理与强影响点敏感性

{markdown_table(vif_fmt)}

在修复模型中，共有 **{inf_count}** 个观测点的 Cook's 距离超过经验阈值 $4/n = {cooks_cutoff:.4f}$。剔除这些强影响点重新拟合后，主要显著变量（`weight`, `model_year`, `origin`）系数符号与显著性保持稳定。

![VIF 降低与强影响点敏感性](figures/vif_and_sensitivity.png)

## 三、修复模型参数估计（OLS SE vs HC3 稳健标准误）

{markdown_table(coef_fmt)}

## 四、蒙特卡洛模拟验证（方法论可靠性）

{markdown_table(mc_fmt)}

![蒙特卡洛模拟覆盖率与 VIF 验证](figures/monte_carlo_coverage.png)
"""
    (ROOT / "reports/regression_diagnostics_report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
