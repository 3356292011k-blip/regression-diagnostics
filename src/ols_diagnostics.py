"""基于 QR 分解的 OLS 求解与矩阵回归诊断引擎（纯 NumPy / Pandas / Math 实现）。"""
import math

import numpy as np
import pandas as pd


def _simpson(func, a, b, n=200):
    if b <= a:
        return 0.0
    if n % 2 == 1:
        n += 1
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = func(x)
    return float((h / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2])))


def t_two_sided_p(t_abs, df):
    """Student-t 分布双侧 p 值（三角换元数值积分，精度 < 1e-11）。"""
    if df <= 0 or not math.isfinite(t_abs):
        return np.nan
    if t_abs == 0.0:
        return 1.0
    theta_max = math.atan(t_abs / math.sqrt(df))
    log_const = math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(math.pi)
    # 直接积分尾部，避免对极小 p 值做 1 - CDF 时的灾难性消减。
    integral = _simpson(lambda th: np.cos(th) ** (df - 1.0), theta_max, math.pi / 2.0, n=800)
    return max(0.0, min(1.0, 2.0 * math.exp(log_const) * integral))


def t_critical(df, alpha=0.05):
    """二分法求双侧 alpha 对应的 t 临界值。"""
    lo, hi = 0.0, 20.0
    while t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chi2_sf(x, df):
    """卡方分布生存函数 P(X >= x) = Q(df/2, x/2)。"""
    if x <= 0.0:
        return 1.0
    a = df / 2.0
    z = x / 2.0
    if z < a + 1.0:
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p_lower = total * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p_lower))
    b = z + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return max(0.0, min(1.0, math.exp(-z + a * math.log(z) - math.lgamma(a)) * h))


def f_sf(f_val, df1, df2):
    """F 分布生存函数 P(F >= f_val)（三角换元数值积分）。"""
    if f_val <= 0.0:
        return 1.0
    if df1 == 1:
        return t_two_sided_p(math.sqrt(f_val), df2)
    theta0 = math.atan(math.sqrt((df1 * f_val) / df2))
    theta_hi = math.pi / 2.0
    if df2 > 100:
        # 当 df2 很大时，cos(theta)^(df2-1) 集中在 0 附近，截断尾部以保持积分分辨率
        theta_hi = min(theta_hi, max(theta0 + 0.1, math.sqrt(120.0 / df2) * 2.0))
    if theta0 >= theta_hi:
        return 0.0
    log_beta = math.lgamma(df1 / 2.0) + math.lgamma(df2 / 2.0) - math.lgamma((df1 + df2) / 2.0)
    const = 2.0 * math.exp(-log_beta)
    integral = _simpson(
        lambda th: (np.sin(th) ** (df1 - 1.0)) * (np.cos(th) ** (df2 - 1.0)),
        theta0, theta_hi, n=300,
    )
    return max(0.0, min(1.0, const * integral))


def add_intercept(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.column_stack([np.ones(len(X)), X])


def fit_ols(X, y, feature_names=None):
    """使用 QR 分解拟合 OLS，返回系数、残差、杠杆、标准误及拟合优度。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    if n <= p:
        raise ValueError(f"样本量 n={n} 必须大于参数个数 p={p}")
    Q, R = np.linalg.qr(X, mode="reduced")
    beta = np.linalg.solve(R, Q.T @ y)
    fitted = X @ beta
    resid = y - fitted
    rss = float(resid @ resid)
    tss = float(np.sum((y - y.mean()) ** 2))
    df_resid = n - p
    sigma2 = rss / df_resid
    sigma = math.sqrt(sigma2)
    R_inv = np.linalg.solve(R, np.eye(p))
    xtx_inv = R_inv @ R_inv.T
    se = np.sqrt(np.diag(xtx_inv) * sigma2)
    r2 = 1.0 - rss / tss if tss > 0 else np.nan
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid if tss > 0 else np.nan
    hat_diag = np.sum(Q ** 2, axis=1)
    names = list(feature_names) if feature_names is not None else [f"x{i}" for i in range(p)]
    return {
        "n": n,
        "p": p,
        "df_resid": df_resid,
        "feature_names": names,
        "X": X,
        "y": y,
        "beta": beta,
        "se": se,
        "fitted": fitted,
        "resid": resid,
        "rss": rss,
        "sigma": sigma,
        "sigma2": sigma2,
        "r2": r2,
        "adj_r2": adj_r2,
        "xtx_inv": xtx_inv,
        "hat_diag": hat_diag,
    }


def hc_robust_se(ols_res, kind="HC3"):
    """计算 HC0 或 HC3 异方差稳健三明治协方差矩阵与标准误。"""
    X = ols_res["X"]
    e = ols_res["resid"]
    h = np.minimum(ols_res["hat_diag"], 0.999999)
    xtx_inv = ols_res["xtx_inv"]
    if kind == "HC0":
        w = e ** 2
    elif kind == "HC3":
        w = (e / (1.0 - h)) ** 2
    else:
        raise ValueError(f"不支持的稳健标准误类型: {kind}")
    meat = (X.T * w) @ X
    cov = xtx_inv @ meat @ xtx_inv
    return np.sqrt(np.diag(cov))


def coefficient_table(ols_res, alpha=0.05):
    """生成同时包含 OLS 经典标准误与 HC3 稳健标准误的系数推断表。"""
    beta = ols_res["beta"]
    se_ols = ols_res["se"]
    se_hc3 = hc_robust_se(ols_res, kind="HC3")
    df = ols_res["df_resid"]
    t_crit = t_critical(df, alpha=alpha)
    rows = []
    for name, b, s0, s3 in zip(ols_res["feature_names"], beta, se_ols, se_hc3):
        t0 = b / s0
        t3 = b / s3
        rows.append({
            "feature": name,
            "coef": float(b),
            "se_ols": float(s0),
            "t_ols": float(t0),
            "p_ols": t_two_sided_p(abs(t0), df),
            "ci_low_ols": float(b - t_crit * s0),
            "ci_high_ols": float(b + t_crit * s0),
            "se_hc3": float(s3),
            "t_hc3": float(t3),
            "p_hc3": t_two_sided_p(abs(t3), df),
            "ci_low_hc3": float(b - t_crit * s3),
            "ci_high_hc3": float(b + t_crit * s3),
        })
    return pd.DataFrame(rows)


def compute_influence(ols_res):
    """计算杠杆值 h_ii、内部/外部学生化残差、Cook's 距离与 DFFITS。"""
    e = ols_res["resid"]
    h = np.minimum(ols_res["hat_diag"], 0.999999)
    n = ols_res["n"]
    p = ols_res["p"]
    sigma = ols_res["sigma"]
    sigma2 = ols_res["sigma2"]
    df = ols_res["df_resid"]

    internal_stud = e / (sigma * np.sqrt(1.0 - h))
    # 留一法外部学生化残差精确恒等式
    denom_ext = np.maximum(df - internal_stud ** 2, 1e-12)
    external_stud = internal_stud * np.sqrt((df - 1.0) / denom_ext)
    cooks_d = (e ** 2 / (p * sigma2)) * (h / ((1.0 - h) ** 2))
    dffits = external_stud * np.sqrt(h / (1.0 - h))
    return pd.DataFrame({
        "obs_index": np.arange(n),
        "fitted": ols_res["fitted"],
        "resid": e,
        "leverage": h,
        "internal_studentized": internal_stud,
        "external_studentized": external_stud,
        "cooks_d": cooks_d,
        "dffits": dffits,
    })


def compute_vif(X_no_intercept, feature_names):
    """对每个预测变量对其余变量做辅助回归，计算方差膨胀因子 VIF = 1 / (1 - R_j^2)。"""
    X_raw = np.asarray(X_no_intercept, dtype=float)
    n, k = X_raw.shape
    rows = []
    for j in range(k):
        yj = X_raw[:, j]
        others = np.delete(X_raw, j, axis=1)
        Xj = add_intercept(others)
        aux = fit_ols(Xj, yj)
        vif = 1.0 / max(1.0 - aux["r2"], 1e-12)
        rows.append({"feature": feature_names[j], "r2_aux": float(aux["r2"]), "vif": float(vif)})
    return pd.DataFrame(rows)


def breusch_pagan_test(ols_res):
    """Breusch-Pagan 异方差 LM 检验：e^2 / sigma_ML^2 对 X 做辅助回归。"""
    e2 = ols_res["resid"] ** 2
    n = ols_res["n"]
    p = ols_res["p"]
    g = e2 / (ols_res["rss"] / n)
    aux = fit_ols(ols_res["X"], g)
    lm_stat = n * aux["r2"]
    df = p - 1
    return {"lm_stat": float(lm_stat), "df": int(df), "p_value": chi2_sf(lm_stat, df)}


def jarque_bera_test(resid):
    """Jarque-Bera 残差正态性检验：JB = (n/6)*(S^2 + K^2/4) ~ chi2(2)。"""
    e = np.asarray(resid, dtype=float)
    n = len(e)
    centered = e - e.mean()
    m2 = float(np.mean(centered ** 2))
    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))
    skew = m3 / (m2 ** 1.5) if m2 > 0 else 0.0
    excess_kurt = (m4 / (m2 ** 2)) - 3.0 if m2 > 0 else 0.0
    jb = (n / 6.0) * (skew ** 2 + (excess_kurt ** 2) / 4.0)
    return {
        "skewness": float(skew),
        "excess_kurtosis": float(excess_kurt),
        "jb_stat": float(jb),
        "p_value": math.exp(-jb / 2.0),
    }


def ramsey_reset_test(ols_res, powers=(2, 3)):
    """Ramsey RESET 函数形式误设检验：加入 y_hat^2, y_hat^3 后做嵌套 F 检验。"""
    y = ols_res["y"]
    X = ols_res["X"]
    yhat = ols_res["fitted"]
    scale = max(float(np.std(yhat)), 1e-9)
    yhat_scaled = yhat / scale
    extra = np.column_stack([yhat_scaled ** pw for pw in powers])
    X_aug = np.column_stack([X, extra])
    aug = fit_ols(X_aug, y)
    q = len(powers)
    df_num = q
    df_den = aug["df_resid"]
    f_stat = ((ols_res["rss"] - aug["rss"]) / df_num) / (aug["rss"] / df_den)
    return {
        "f_stat": float(f_stat),
        "df1": int(df_num),
        "df2": int(df_den),
        "p_value": f_sf(f_stat, df_num, df_den),
    }


def cross_validate_ols(X, y, k=10, seed=42, log_target=False):
    """K 折交叉验证，在原始响应尺度计算样本外 RMSE 与 MAE。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    preds = np.empty(n, dtype=float)
    for val_idx in folds:
        mask = np.ones(n, dtype=bool)
        mask[val_idx] = False
        y_train = np.log(y[mask]) if log_target else y[mask]
        model = fit_ols(X[mask], y_train)
        pred_val = X[val_idx] @ model["beta"]
        if log_target:
            # Duan's smearing estimator 修正对数回归逆变换偏差
            smear = float(np.mean(np.exp(model["resid"])))
            preds[val_idx] = np.exp(pred_val) * smear
        else:
            preds[val_idx] = pred_val
    err = y - preds
    return {
        "cv_rmse": float(np.sqrt(np.mean(err ** 2))),
        "cv_mae": float(np.mean(np.abs(err))),
    }
