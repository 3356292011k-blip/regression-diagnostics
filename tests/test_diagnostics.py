"""回归诊断矩阵公式与分布函数的单元测试（含留一法 Cook's D 恒等式验证）。"""
import unittest

import numpy as np

from src.ols_diagnostics import (
    add_intercept,
    breusch_pagan_test,
    chi2_sf,
    compute_influence,
    compute_vif,
    f_sf,
    fit_ols,
    hc_robust_se,
    jarque_bera_test,
    ramsey_reset_test,
    t_two_sided_p,
)


class DiagnosticsMathTest(unittest.TestCase):
    def test_ols_hat_trace_and_exact_fit(self):
        rng = np.random.default_rng(0)
        X = add_intercept(rng.normal(size=(50, 3)))
        beta_true = np.array([2.0, -1.5, 0.8, 3.2])
        y = X @ beta_true
        res = fit_ols(X, y)
        np.testing.assert_allclose(res["beta"], beta_true, atol=1e-10)
        self.assertAlmostEqual(float(np.sum(res["hat_diag"])), 4.0, places=10)
        self.assertAlmostEqual(res["r2"], 1.0, places=10)

    def test_cooks_distance_matches_leave_one_out_identity(self):
        rng = np.random.default_rng(12)
        X = add_intercept(rng.normal(size=(30, 2)))
        y = 1.0 + 2.0 * X[:, 1] - 0.5 * X[:, 2] + rng.normal(scale=0.5, size=30)
        res = fit_ols(X, y)
        inf = compute_influence(res)
        xtx = X.T @ X
        for i in [0, 5, 17]:
            X_loo = np.delete(X, i, axis=0)
            y_loo = np.delete(y, i, axis=0)
            beta_loo = fit_ols(X_loo, y_loo)["beta"]
            diff = res["beta"] - beta_loo
            cooks_loo = float((diff.T @ xtx @ diff) / (res["p"] * res["sigma2"]))
            self.assertAlmostEqual(float(inf.loc[i, "cooks_d"]), cooks_loo, places=10)

    def test_vif_orthogonal_and_collinear(self):
        rng = np.random.default_rng(3)
        z1 = rng.normal(size=200)
        z2 = rng.normal(size=200)
        x2_corr = 0.9 * z1 + np.sqrt(1 - 0.81) * z2
        vif_df = compute_vif(np.column_stack([z1, x2_corr]), ["x1", "x2"]).set_index("feature")
        emp_r2 = np.corrcoef(z1, x2_corr)[0, 1] ** 2
        self.assertAlmostEqual(float(vif_df.loc["x1", "vif"]), 1.0 / (1.0 - emp_r2), places=6)
        self.assertGreater(float(vif_df.loc["x1", "vif"]), 4.0)

    def test_distribution_survival_functions(self):
        # chi2(df=2) at 5.9914645 has p = 0.05
        self.assertAlmostEqual(chi2_sf(5.9914645, 2), 0.05, places=5)
        # Normal(0,1) ~ t(df=10000) at 1.95996 has two-sided p = 0.05
        self.assertAlmostEqual(t_two_sided_p(1.959964, 10000), 0.05, places=4)
        # F(1, 10000) = t^2
        self.assertAlmostEqual(f_sf(1.959964 ** 2, 1, 10000), 0.05, places=4)
        # 极小尾概率必须保留数量级，不能因 1-CDF 消减而停在约 1e-14。
        self.assertAlmostEqual(t_two_sided_p(8.94, 384) / 1.659599012934393e-17, 1.0, places=3)
        self.assertAlmostEqual(t_two_sided_p(15.47, 384) / 2.64558061364953e-42, 1.0, places=3)

    def test_diagnostic_tests_detect_violations(self):
        rng = np.random.default_rng(99)
        x = rng.uniform(1.0, 5.0, size=150)
        X = add_intercept(x)
        # 非线性 + 异方差数据
        y = 2.0 + 1.5 * (x ** 2) + rng.normal(scale=0.4 * (x ** 2))
        res = fit_ols(X, y)
        self.assertLess(ramsey_reset_test(res)["p_value"], 1e-5)
        self.assertLess(breusch_pagan_test(res)["p_value"], 1e-3)
        self.assertGreater(hc_robust_se(res, "HC3")[1], 0.0)
        jb = jarque_bera_test(rng.normal(size=500))
        self.assertGreater(jb["p_value"], 0.01)


if __name__ == "__main__":
    unittest.main()
