# 多元线性回归诊断、假设违背修复与蒙特卡洛验证

本项目面向应用统计学与计量经济学核心方法论，不依赖 `statsmodels` 黑盒调包，基于 `NumPy` **QR 分解**从零实现线性回归矩阵诊断引擎、**HC3 异方差稳健标准误**与**蒙特卡洛模拟验证**，并在 **UCI Auto MPG** 公开数据集上完成“基准诊断 → 假设违背修复 → 样本外交叉验证”的完整实证闭环。

![基准 OLS 四合一诊断图](reports/figures/diagnostic_4panel.png)

## 核心结论

1. **基准 OLS 存在显著的函数形式误设、异方差与多重共线性**（392 条完整样本）：
   - Ramsey RESET 非线性检验 $F=66.79$（$p=1.37\times 10^{-25}$），Breusch-Pagan 异方差检验 $LM=35.09$（$p=2.58\times 10^{-5}$），Jarque-Bera 正态性检验 $JB=34.45$（$p=3.30\times 10^{-8}$）。
   - `displacement`、`weight`、`cylinders` 存在强多重共线性，其中 `displacement` 的 VIF 高达 **22.94**。
2. **对数变换与共线性治理显著改善拟合与样本外预测**：
   - 将响应变量变换为 `log(mpg)` 并剔除冗余变量 `displacement` 后，最高 VIF 从 **22.94** 降至 **9.26**，$R^2$ 从 **0.8242** 提升至 **0.8789**。
   - 在原始 `mpg` 尺度下（采用 **Duan's smearing estimator** 修正对数逆变换偏差），10 折交叉验证 RMSE 从 **3.372 MPG** 降至 **2.997 MPG**（下降 **11.1%**），MAE 从 **2.568** 降至 **2.155 MPG**。
3. **蒙特卡洛模拟（800 次重复）定量验证了 HC3 稳健推断与 VIF 理论**：
   - 异方差设定下，普通 OLS 的 95% 置信区间真实覆盖率跌至 **65.8%**，而 **HC3 三明治标准误**将覆盖率恢复至 **93.5%**；同方差设定下 Breusch-Pagan 检验的一类错误率为 **5.8%**（接近名义水平 5%）。
   - 当预测变量相关系数 $\rho$ 从 `0` 升至 `0.95` 时，400 次重复实验的经验 $\text{SD}(\hat{\beta}_1)$ 与理论公式 $\sqrt{\text{VIF}}\cdot\sigma/\sqrt{n-1}$ 高度吻合。

![蒙特卡洛模拟覆盖率与 VIF 验证](reports/figures/monte_carlo_coverage.png)

## 技术亮点（纯手写矩阵实现）

- **自研诊断引擎**（[`src/ols_diagnostics.py`](src/ols_diagnostics.py)）：基于 QR 分解求解 OLS，手写帽子矩阵杠杆 $h_{ii}$、留一法外部学生化残差、**Cook's 距离 / DFFITS**、**VIF**、**Breusch-Pagan**、**Ramsey RESET**、**Jarque-Bera** 与 **HC0/HC3 三明治协方差矩阵**，并通过三角换元数值积分实现精确 Student-t / F / $\chi^2$ 分布 p 值。
- **单元测试验证数学恒等式**（[`tests/test_diagnostics.py`](tests/test_diagnostics.py)）：直接验证诊断引擎计算的 Cook's 距离与逐点留一法（Leave-One-Out）重拟合公式 $\frac{(\hat{\beta}-\hat{\beta}_{(-i)})^T X^T X (\hat{\beta}-\hat{\beta}_{(-i)})}{p\hat{\sigma}^2}$ 在 `1e-10` 精度内完全一致。

## 快速复现

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 1. 运行 5 项数学恒等式与分布函数单元测试
python -m unittest discover -s tests -v

# 2. 下载 UCI Auto MPG 原始数据并执行全量诊断、蒙特卡洛模拟与报告生成
python scripts/download_data.py
python run.py
```

## 项目结构

| 路径 | 用途 |
| --- | --- |
| [`src/ols_diagnostics.py`](src/ols_diagnostics.py) | QR 分解 OLS、HC3 稳健标准误、VIF、Cook's D、BP/RESET/JB 检验与 K 折 CV |
| [`src/simulation.py`](src/simulation.py) | 蒙特卡洛模拟（HC3 覆盖率校准、BP 一类错误率、VIF 方差膨胀验证） |
| [`src/charts.py`](src/charts.py) | 生成四合一诊断图、修复前后对比图、VIF/敏感性图与蒙特卡洛图 |
| [`run.py`](run.py) | 一键运行实证诊断、模拟实验并输出 [研究报告](reports/regression_diagnostics_report.md) 与 CSV |
| [`tests/test_diagnostics.py`](tests/test_diagnostics.py) | 矩阵诊断公式与分布函数的单元测试 |

## 数据来源

- Chen, D. / Quinlan, R. (1993). [Auto MPG](https://doi.org/10.24432/C5859H). UCI Machine Learning Repository (CC BY 4.0，398 行，剔除 6 行缺失 `horsepower` 后分析 392 条完整记录)。
