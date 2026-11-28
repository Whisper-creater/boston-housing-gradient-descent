# 波士顿房价预测：梯度下降与网格搜索

这是一个线性回归练习。程序读取仓库中的波士顿房价 CSV，根据平均房间数、到就业中心的距离等特征，预测各地区自住房屋价值的中位数（千美元）。

## 仓库脚本

| 脚本 | 说明 |
| --- | --- |
| `波士顿房价预测梯度下降法.py` | 基线版本：`StandardScaler` 标准化 + 默认参数 `SGDRegressor`，划分训练集/测试集并输出 MAE、MSE、RMSE。 |
| `boston_housing_cv_gridsearch.py` | 交叉验证 + 网格搜索版本：5 折 `cross_val_score` 评估 RMSE，`GridSearchCV` 搜索正则化与学习率相关超参数，并与基线对比测试集指标。 |

## 运行方法

克隆仓库后，在项目目录中安装依赖并运行脚本：

```bash
python -m pip install numpy pandas scikit-learn
python "波士顿房价预测梯度下降法.py"
python boston_housing_cv_gridsearch.py
```

脚本会自动读取同目录下的 `boston_house_prices.csv`。

## 基线实现流程

1. 按 80% 和 20% 划分训练集和测试集。
2. 用训练集拟合 `StandardScaler`，再对两组数据应用相同的标准化。
3. 用 `SGDRegressor` 训练线性回归模型，输出模型系数、截距和测试集预测结果。
4. 计算 MAE（平均绝对误差）、MSE（均方误差）和 RMSE（均方根误差）。

## 交叉验证与网格搜索

网格搜索覆盖以下超参数，5 折交叉验证以 RMSE 选择最优参数：

| 超参数 | 候选值 |
| --- | --- |
| `loss` | `squared_error` |
| `penalty` | `l2`、`l1`、`elasticnet`、`None` |
| `alpha` | `1e-4`、`3e-4`、`1e-3`、`3e-3`、`1e-2` |
| `learning_rate` | `constant`、`optimal` |
| `eta0` | `1e-2`、`3e-2`、`1e-1` |
| `max_iter` | `2000`、`5000` |

最佳参数：`alpha=0.01`、`eta0=0.01`、`learning_rate=optimal`、`penalty=l2`、`max_iter=2000`、`loss=squared_error`。

## 测试集指标对比

数据切分使用 `random_state=17`；房价单位为千美元，指标越低越好。

| 方案 | MAE ↓ | MSE ↓ | RMSE ↓ |
| --- | --- | --- | --- |
| 基线 SGD 默认参数 | 2.915 | 19.201 | 4.382 |
| 网格搜索 SGD（5 折 CV 选参） | 3.011 | 19.703 | 4.439 |

5 折交叉验证基线平均 RMSE 约为 5.016。这份测试集上网格搜索没有带来 RMSE 提升；基线模型在测试集上略优，网格参数更偏向交叉验证内的稳定性。

> 说明：SGD 随机梯度下降的训练结果会受 scikit-learn 版本、默认参数和随机初始化影响，重新运行时指标可能出现小幅波动。
