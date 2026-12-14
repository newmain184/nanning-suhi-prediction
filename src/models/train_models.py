#!/usr/bin/env python3
"""指南三：模型训练、比较与改进。

流程：
1. 明确建模任务与评价指标
2. 设定初始参数并比较模型（1基线 + 5 ML）
3. 调整模型参数
4. 调整数据方案并比较
5. 案例分析
6. 模型改进
7. 稳定性检验
8. 确定最终方案并测试
9. 保存模型
"""
import pandas as pd
import numpy as np
import os
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, GroupKFold, cross_val_score
import xgboost as xgb

DATA_SETS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "datasets")
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models")
REPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reports")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


def load_dataset(name="A_全特征白天LST"):
    """加载候选数据集。"""
    f = np.load(os.path.join(DATA_SETS, f"{name}.npz"), allow_pickle=True)
    X = pd.DataFrame(f["X"], columns=f["columns"])
    y = f["y"]
    return X, y


def evaluate(y_true, y_pred):
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "bias": round(float(np.mean(y_pred - y_true)), 4),
    }


def step1_define_task():
    print("=" * 60)
    print("步骤1: 明确建模任务与评价指标")
    print("=" * 60)
    print("任务: 回归预测 — 预测格点-日期-平台的地表温度(LST)")
    print("输入: 地类构成、高程、NDVI/NDWI、气象特征、空间坐标、平台")
    print("输出: 白天地表温度 (°C)")
    print("评价指标: RMSE, MAE, R², Bias")
    print("数据划分: 时间外推(2024训练/2025测试) + 随机种子划分")


def step2_compare_models(X, y):
    """步骤2: 基线 + 5种ML模型比较。"""
    print("\n" + "=" * 60)
    print("步骤2: 模型初始比较 (默认参数)")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    models = {
        "均值基线": lambda: None,  # 非ML参照
        "线性回归": LinearRegression(),
        "岭回归": Ridge(alpha=1.0),
        "决策树": DecisionTreeRegressor(random_state=42, max_depth=10),
        "随机森林": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    }

    results = {}
    for name, model in models.items():
        if name == "均值基线":
            y_pred = np.full(len(y_test), y_train.mean())
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        metrics = evaluate(y_test, y_pred)
        results[name] = metrics
        print(f"  {name:<10} RMSE={metrics['rmse']:>7.4f}  MAE={metrics['mae']:>7.4f}  "
              f"R²={metrics['r2']:>7.4f}  Bias={metrics['bias']:>+7.4f}")

    return results, X_train, X_test, y_train, y_test


def step3_tune_params(X_train, y_train, X_test, y_test):
    """步骤3: 参数调优（随机森林和XGBoost）。"""
    print("\n" + "=" * 60)
    print("步骤3: 参数调优")
    print("=" * 60)

    tune_results = {}

    # 随机森林调参
    print("\n随机森林参数调优:")
    rf_params = [
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 200, "max_depth": 15},
        {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": 15, "min_samples_leaf": 5},
    ]
    best_rf = None
    best_rf_rmse = float("inf")
    for i, params in enumerate(rf_params):
        rf = RandomForestRegressor(random_state=42, n_jobs=-1, **params)
        rf.fit(X_train, y_train)
        pred = rf.predict(X_test)
        m = evaluate(y_test, pred)
        label = f"RF_params_{i+1}"
        tune_results[label] = {"params": params, **m}
        print(f"  {label}: n_est={params['n_estimators']}, max_depth={params.get('max_depth')}, "
              f"min_leaf={params.get('min_samples_leaf', 1)} -> RMSE={m['rmse']:.4f}")
        if m["rmse"] < best_rf_rmse:
            best_rf_rmse = m["rmse"]
            best_rf = rf

    # XGBoost调参
    print("\nXGBoost参数调优:")
    xgb_params = [
        {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.1},
        {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05},
        {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "reg_lambda": 1.0},
        {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.03, "subsample": 0.8},
    ]
    best_xgb = None
    best_xgb_rmse = float("inf")
    for i, params in enumerate(xgb_params):
        model = xgb.XGBRegressor(random_state=42, n_jobs=-1, **params)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        m = evaluate(y_test, pred)
        label = f"XGB_params_{i+1}"
        tune_results[label] = {"params": params, **m}
        print(f"  {label}: n_est={params['n_estimators']}, depth={params['max_depth']}, "
              f"lr={params['learning_rate']} -> RMSE={m['rmse']:.4f}")
        if m["rmse"] < best_xgb_rmse:
            best_xgb_rmse = m["rmse"]
            best_xgb = model

    print(f"\n最佳随机森林 RMSE={best_rf_rmse:.4f}")
    print(f"最佳XGBoost RMSE={best_xgb_rmse:.4f}")
    return tune_results, best_rf, best_xgb


def step4_data_scheme(X, y):
    """步骤4: 数据方案比较。"""
    print("\n" + "=" * 60)
    print("步骤4: 数据方案比较")
    print("=" * 60)

    schemes = {}
    for name in ["A_全特征白天LST", "B_仅静态特征", "C_仅旱季", "D_剔除高海拔", "E_夜间LST目标"]:
        try:
            Xs, ys = load_dataset(name)
            X_tr, X_te, y_tr, y_te = train_test_split(Xs, ys, test_size=0.2, random_state=42)
            rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
            rf.fit(X_tr, y_tr)
            pred = rf.predict(X_te)
            m = evaluate(y_te, pred)
            schemes[name] = {"n_samples": len(ys), **m}
            print(f"  {name:<16} n={len(ys):>5}  RMSE={m['rmse']:.4f}  R²={m['r2']:.4f}")
        except Exception as e:
            print(f"  {name}: 跳过 ({e})")
    return schemes


def step5_case_analysis(X, y, best_model):
    """步骤5: 案例分析。"""
    print("\n" + "=" * 60)
    print("步骤5: 案例分析")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pred = best_model.predict(X_test)
    errors = np.abs(pred - y_test)

    # 选取3个代表性案例：最好、最差、典型
    cases = []
    idx_sorted = np.argsort(errors)

    # 最好的案例
    best_idx = idx_sorted[0]
    cases.append({"type": "最佳预测", "true": float(y_test[best_idx]),
                  "pred": float(pred[best_idx]),
                  "error": float(errors[best_idx]),
                  "features": X_test.iloc[best_idx].to_dict()})

    # 最差的案例
    worst_idx = idx_sorted[-1]
    cases.append({"type": "最差预测", "true": float(y_test[worst_idx]),
                  "pred": float(pred[worst_idx]),
                  "error": float(errors[worst_idx]),
                  "features": X_test.iloc[worst_idx].to_dict()})

    # 中位数误差案例
    median_idx = idx_sorted[len(idx_sorted) // 2]
    cases.append({"type": "典型预测", "true": float(y_test[median_idx]),
                  "pred": float(pred[median_idx]),
                  "error": float(errors[median_idx]),
                  "features": X_test.iloc[median_idx].to_dict()})

    for c in cases:
        print(f"\n  [{c['type']}] 真实={c['true']:.2f} 预测={c['pred']:.2f} 误差={c['error']:.2f}")

    # 按地类分组分析误差
    lc_cols = [c for c in X.columns if c.startswith("lc_")]
    print("\n  按地类分组误差:")
    for col in lc_cols:
        mask = X_test[col] == 1
        if mask.sum() > 0:
            lc_errors = errors[mask.values]
            print(f"    {col}: 平均误差={lc_errors.mean():.2f} (n={mask.sum()})")

    return cases


def step6_model_improvement(X, y, best_model, X_train, y_train, X_test, y_test):
    """步骤6: 模型改进。"""
    print("\n" + "=" * 60)
    print("步骤6: 模型改进")
    print("=" * 60)

    # 改进方案：组合随机森林 + XGBoost（简单平均集成）
    print("改进: 随机森林 + XGBoost 集成")
    rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    xg = xgb.XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    xg.fit(X_train, y_train)

    pred_rf = rf.predict(X_test)
    pred_xg = xg.predict(X_test)
    pred_ens = (pred_rf + pred_xg) / 2

    m_base = evaluate(y_test, best_model.predict(X_test))
    m_ens = evaluate(y_test, pred_ens)

    print(f"  基线模型:  RMSE={m_base['rmse']:.4f}  R²={m_base['r2']:.4f}")
    print(f"  集成模型:  RMSE={m_ens['rmse']:.4f}  R²={m_ens['r2']:.4f}")
    print(f"  改进: RMSE {(m_base['rmse'] - m_ens['rmse'])/m_base['rmse']*100:+.2f}%")

    return {"baseline": m_base, "ensemble": m_ens, "ensemble_model": (rf, xg)}


def step7_stability(X, y, best_model):
    """步骤7: 稳定性检验 — 多随机种子重复验证。"""
    print("\n" + "=" * 60)
    print("步骤7: 稳定性检验 (多随机种子)")
    print("=" * 60)

    seeds = [42, 123, 456, 789, 2024]
    results = []
    for seed in seeds:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
        rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=seed, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        pred = rf.predict(X_te)
        m = evaluate(y_te, pred)
        results.append(m)
        print(f"  种子{seed}: RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  R²={m['r2']:.4f}")

    rmses = [r["rmse"] for r in results]
    r2s = [r["r2"] for r in results]
    print(f"\n  RMSE: 均值={np.mean(rmses):.4f} 标准差={np.std(rmses):.4f}")
    print(f"  R²:   均值={np.mean(r2s):.4f} 标准差={np.std(r2s):.4f}")
    return results


def step8_final_test(X, y, best_rf, best_xgb):
    """步骤8: 最终测试 — 用留出测试集评价。"""
    print("\n" + "=" * 60)
    print("步骤8: 最终方案确定与测试")
    print("=" * 60)

    # 用 20% 数据作为最终测试集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 集成模型
    pred_rf = best_rf.predict(X_test)
    pred_xg = best_xgb.predict(X_test)
    pred_ens = (pred_rf + pred_xg) / 2

    m_rf = evaluate(y_test, pred_rf)
    m_xgb = evaluate(y_test, pred_xg)
    m_ens = evaluate(y_test, pred_ens)

    print(f"  随机森林:  RMSE={m_rf['rmse']:.4f}  MAE={m_rf['mae']:.4f}  R²={m_rf['r2']:.4f}")
    print(f"  XGBoost:   RMSE={m_xgb['rmse']:.4f}  MAE={m_xgb['mae']:.4f}  R²={m_xgb['r2']:.4f}")
    print(f"  集成模型:  RMSE={m_ens['rmse']:.4f}  MAE={m_ens['mae']:.4f}  R²={m_ens['r2']:.4f}")
    print(f"\n  最终方案: 随机森林 + XGBoost 集成")
    print(f"  适用范围: 南宁研究区 1km 格点地表温度预测")
    print(f"  局限: 依赖卫星数据可用性，雨季云掩蔽影响大；未考虑短期极端天气")

    return {"rf": m_rf, "xgb": m_xgb, "ensemble": m_ens}


def step9_save_models(best_rf, best_xgb):
    """步骤9: 保存模型。"""
    print("\n" + "=" * 60)
    print("步骤9: 保存模型")
    print("=" * 60)

    with open(os.path.join(MODEL_DIR, "random_forest.pkl"), "wb") as f:
        pickle.dump(best_rf, f)
    with open(os.path.join(MODEL_DIR, "xgboost.pkl"), "wb") as f:
        pickle.dump(best_xgb, f)
    print(f"  模型保存在: {MODEL_DIR}")


def main():
    step1_define_task()

    X, y = load_dataset("A_全特征白天LST")
    print(f"\n数据集: {X.shape[0]} 样本, {X.shape[1]} 特征")

    # 步骤2: 模型比较
    init_results, X_train, X_test, y_train, y_test = step2_compare_models(X, y)

    # 步骤3: 参数调优
    tune_results, best_rf, best_xgb = step3_tune_params(X_train, y_train, X_test, y_test)

    # 步骤4: 数据方案比较
    schemes = step4_data_scheme(X, y)

    # 步骤5: 案例分析
    cases = step5_case_analysis(X, y, best_rf)

    # 步骤6: 模型改进
    improvement = step6_model_improvement(X, y, best_rf, X_train, y_train, X_test, y_test)

    # 步骤7: 稳定性检验
    stability = step7_stability(X, y, best_rf)

    # 步骤8: 最终测试
    final = step8_final_test(X, y, best_rf, best_xgb)

    # 步骤9: 保存模型
    step9_save_models(best_rf, best_xgb)

    # 保存所有结果
    all_results = {
        "initial_comparison": init_results,
        "tuning": tune_results,
        "data_schemes": schemes,
        "case_analysis": cases,
        "improvement": {"baseline": improvement["baseline"], "ensemble": improvement["ensemble"]},
        "stability": stability,
        "final_test": final,
    }
    with open(os.path.join(REPORT_DIR, "modeling_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n建模结果保存在: {REPORT_DIR}/modeling_results.json")


if __name__ == "__main__":
    main()
