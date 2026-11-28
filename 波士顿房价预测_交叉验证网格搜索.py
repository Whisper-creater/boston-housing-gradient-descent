"""
波士顿房价预测：交叉验证 + 网格搜索版本

流程：
1. 读取仓库中的波士顿房价 CSV，拆分特征 X 与目标 y（自住房屋价值中位数，单位：千美元）。
2. 按 80% / 20% 划分训练集与测试集，random_state=17 保证可复现。
3. 使用 StandardScaler 对训练集拟合，并同步变换测试集。
4. 基线模型：默认参数的 SGDRegressor，输出测试集 MAE / MSE / RMSE。
5. 交叉验证：5 折 cross_val_score，输出每折与平均 RMSE。
6. 网格搜索：GridSearchCV 搜索正则化强度、学习率策略、初始学习率与迭代轮数，
   以交叉验证 RMSE 选择最佳参数，再在测试集上评估。
7. 对比基线与网格搜索模型在测试集上的 MAE / MSE / RMSE。

注意：SGD 结果受 scikit-learn 版本、默认参数与随机初始化影响，重复运行可能有小幅波动。
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

# 1. 加载数据
data_path = Path(__file__).with_name("boston_house_prices.csv")
housing = pd.read_csv(data_path, encoding="utf-8-sig")

target_column = "自住房屋价值中位数（千美元）"
X = housing.drop(columns=target_column).to_numpy()
y = housing[target_column].to_numpy()

# 2. 划分训练集 / 测试集；random_state=17 固定随机切分结果
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=17
)

# 3. 特征标准化：只在训练集上 fit，再变换测试集
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. 基线模型：默认参数的 SGDRegressor
baseline = SGDRegressor(random_state=17)
baseline.fit(X_train, y_train)
y_pred_baseline = baseline.predict(X_test)

baseline_mae = mean_absolute_error(y_test, y_pred_baseline)
baseline_mse = mean_squared_error(y_test, y_pred_baseline)
baseline_rmse = root_mean_squared_error(y_test, y_pred_baseline)

print("=== 基线 SGDRegressor（默认参数） ===")
print(f"MAE: {baseline_mae:.4f}")
print(f"MSE: {baseline_mse:.4f}")
print(f"RMSE: {baseline_rmse:.4f}")

# 5. 交叉验证：5 折，评分使用负 RMSE，取负后得到正数 RMSE
cv_rmse = cross_val_score(
    baseline, X_train, y_train, cv=5, scoring="neg_root_mean_squared_error"
)
print("\n=== 5 折交叉验证 RMSE（基线模型） ===")
for fold_idx, value in enumerate(-cv_rmse, start=1):
    print(f"折 {fold_idx}: {value:.4f}")
print(f"平均 CV RMSE: {-cv_rmse.mean():.4f}")

# 6. 网格搜索：在以下超参数组合中寻找交叉验证 RMSE 最优的模型
param_grid = {
    "loss": ["squared_error"],
    "penalty": ["l2", "l1", "elasticnet", None],
    "alpha": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "learning_rate": ["constant", "optimal"],
    "eta0": [1e-2, 3e-2, 1e-1],
    "max_iter": [2000, 5000],
}

grid_search = GridSearchCV(
    estimator=SGDRegressor(random_state=17),
    param_grid=param_grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    refit=True,
)
grid_search.fit(X_train, y_train)

y_pred_grid = grid_search.predict(X_test)
grid_mae = mean_absolute_error(y_test, y_pred_grid)
grid_mse = mean_squared_error(y_test, y_pred_grid)
grid_rmse = root_mean_squared_error(y_test, y_pred_grid)

print("\n=== 网格搜索最优模型 ===")
print("最佳参数:", grid_search.best_params_)
print(f"最佳 CV RMSE: {-grid_search.best_score_:.4f}")
print(f"测试集 MAE: {grid_mae:.4f}")
print(f"测试集 MSE: {grid_mse:.4f}")
print(f"测试集 RMSE: {grid_rmse:.4f}")

# 7. 基线 vs 网格搜索对比
print("\n=== 测试集指标对比 ===")
print(f"基线 RMSE: {baseline_rmse:.4f} | 网格搜索 RMSE: {grid_rmse:.4f}")
if grid_rmse < baseline_rmse:
    print("网格搜索模型在测试集 RMSE 上更优。")
else:
    print("基线模型在测试集 RMSE 上更优；网格参数更偏向交叉验证内的稳定性。")
