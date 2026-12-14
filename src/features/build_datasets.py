#!/usr/bin/env python3
"""构建并比较至少五套候选数据集。

候选方案设计依据 EDA 发现：
- Q1: 城乡温差显著 -> 需要区分城区/郊区
- Q3: 地类影响大 -> 地类特征重要
- Q4: 气象影响热岛 -> 气象特征重要
- Q5: 高程混淆 -> 必须控制高程
- Q6: 平台差异 -> 平台作为特征

五套候选数据集：
A. 基础方案：全部特征，白天LST为目标
B. 仅静态特征：地类+DEM+Landsat指数（不含气象）
C. 仅旱季：剔除雨季样本（云掩蔽少）
D. 高海拔剔除：剔除高程>500m的样本（控制混淆）
E. 夜间LST为目标：改用夜间LST
"""
import pandas as pd
import numpy as np
import os
import json

DATA_PROC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "processed")
DATA_SETS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "datasets")
os.makedirs(DATA_SETS, exist_ok=True)


def load_clean():
    df = pd.read_csv(os.path.join(DATA_PROC, "integrated_clean.csv"))
    df["date"] = pd.to_datetime(df["date"])
    return df


FEATURES_STATIC = ["landcover_code", "elevation", "ndvi", "ndwi"]
FEATURES_MET = ["temp_mean", "precip_sum", "wind_max", "rh_mean", "cloud_mean"]
FEATURES_SPATIAL = ["lat", "lon"]
FEATURES_PLATFORM = ["platform"]

# 地类 one-hot 编码映射
LC_CODES = [10, 20, 30, 40, 50, 60, 80, 90]


def encode_features(df, target_col, include_met=True, include_platform=True):
    """编码特征，返回 X, y。"""
    feat_cols = FEATURES_STATIC + FEATURES_SPATIAL
    if include_met:
        feat_cols += FEATURES_MET
    if include_platform:
        feat_cols += FEATURES_PLATFORM

    X = df[feat_cols].copy()
    # 地类 one-hot
    for code in LC_CODES:
        X[f"lc_{code}"] = (X["landcover_code"] == code).astype(int)
    X = X.drop(columns=["landcover_code"])
    # 平台 one-hot
    if include_platform:
        X["platform_mod"] = (X["platform"] == "MOD11A1").astype(int)
        X = X.drop(columns=["platform"])

    y = df[target_col].values
    return X, y


def build_dataset_a(df):
    """方案A：基础方案 — 全部特征，白天LST为目标。"""
    sub = df.dropna(subset=["lst_day"]).dropna(subset=FEATURES_MET + FEATURES_STATIC, how="any")
    X, y = encode_features(sub, "lst_day", include_met=True, include_platform=True)
    return {"name": "A_全特征白天LST", "desc": "全部特征(地类+DEM+指数+气象+平台)，白天LST为目标",
            "X": X, "y": y, "n": len(sub)}


def build_dataset_b(df):
    """方案B：仅静态特征 — 不含气象，白天LST为目标。"""
    sub = df.dropna(subset=["lst_day"]).dropna(subset=FEATURES_STATIC, how="any")
    X, y = encode_features(sub, "lst_day", include_met=False, include_platform=True)
    return {"name": "B_仅静态特征", "desc": "仅地类+DEM+指数+平台(不含气象)，白天LST为目标",
            "X": X, "y": y, "n": len(sub)}


def build_dataset_c(df):
    """方案C：仅旱季 — 剔除雨季(6-8月)样本。"""
    sub = df.dropna(subset=["lst_day"]).dropna(subset=FEATURES_MET + FEATURES_STATIC, how="any")
    sub = sub[~sub["date"].dt.month.isin([6, 7, 8])]
    X, y = encode_features(sub, "lst_day", include_met=True, include_platform=True)
    return {"name": "C_仅旱季", "desc": "剔除雨季(6-8月)云掩蔽严重样本，全特征白天LST",
            "X": X, "y": y, "n": len(sub)}


def build_dataset_d(df):
    """方案D：高海拔剔除 — 控制高程混淆。"""
    sub = df.dropna(subset=["lst_day"]).dropna(subset=FEATURES_MET + FEATURES_STATIC, how="any")
    sub = sub[sub["elevation"] <= 500]  # 剔除>500m的山地
    X, y = encode_features(sub, "lst_day", include_met=True, include_platform=True)
    return {"name": "D_剔除高海拔", "desc": "剔除高程>500m样本以控制地形混淆，全特征白天LST",
            "X": X, "y": y, "n": len(sub)}


def build_dataset_e(df):
    """方案E：夜间LST为目标。"""
    sub = df.dropna(subset=["lst_night"]).dropna(subset=FEATURES_MET + FEATURES_STATIC, how="any")
    X, y = encode_features(sub, "lst_night", include_met=True, include_platform=True)
    return {"name": "E_夜间LST目标", "desc": "全部特征，夜间LST为目标(夜间热岛通常更强)",
            "X": X, "y": y, "n": len(sub)}


def main():
    print("=" * 60)
    print("构建候选数据集")
    print("=" * 60)
    df = load_clean()
    print(f"清洗后数据: {len(df)} 条")

    datasets = [
        build_dataset_a(df),
        build_dataset_b(df),
        build_dataset_c(df),
        build_dataset_d(df),
        build_dataset_e(df),
    ]

    print("\n候选数据集汇总:")
    print(f"{'方案':<16} {'样本数':>8} {'特征数':>8} {'目标均值':>10} {'目标标准差':>10}")
    print("-" * 56)
    summary = []
    for ds in datasets:
        X, y = ds["X"], ds["y"]
        print(f"{ds['name']:<16} {ds['n']:>8} {X.shape[1]:>8} {y.mean():>10.2f} {y.std():>10.2f}")
        summary.append({
            "name": ds["name"], "desc": ds["desc"],
            "n_samples": int(ds["n"]), "n_features": int(X.shape[1]),
            "target_mean": round(float(y.mean()), 2),
            "target_std": round(float(y.std()), 2),
        })
        # 保存数据集
        out = os.path.join(DATA_SETS, f"{ds['name']}.npz")
        np.savez(out, X=X.values, y=y, columns=list(X.columns), allow_pickle=True)

    with open(os.path.join(DATA_SETS, "candidate_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n数据集保存在: {DATA_SETS}")
    print("\n推荐方案: A_全特征白天LST (样本量充足，特征完整，目标为白天LST)")
    print("备选方案: D_剔除高海拔 (控制地形混淆)")
    return datasets


if __name__ == "__main__":
    main()
