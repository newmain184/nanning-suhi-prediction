#!/usr/bin/env python3
"""探索性数据分析 (EDA)。

围绕选定任务提出并回答至少 5 个数据分析问题：
1. LST 的空间分布特征 — 城乡梯度
2. LST 的时间变化 — 月度/季节
3. 地表温度与地类的关系
4. 气象条件对热岛强度的影响
5. 高程对地表温度的混淆效应
6. 不同平台(Terra/Aqua)的差异

输出：reports/figures/ 下的图表，以及统计结果摘要
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import os

DATA_PROC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "processed")
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_data():
    df = pd.read_csv(os.path.join(DATA_PROC, "integrated_clean.csv"))
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["doy"] = df["date"].dt.dayofyear
    return df


def q1_spatial_gradient(df):
    """问题1：城乡地表温度梯度是什么样的？"""
    print("\n[Q1] 城乡地表温度梯度")
    # 用建成区代码(50)作为城区标识，其他为郊区
    df["is_urban"] = df["landcover_code"] == 50
    urban = df[df["is_urban"]]["lst_day"].dropna()
    rural = df[~df["is_urban"]]["lst_day"].dropna()
    print(f"  城区白天LST均值: {urban.mean():.2f}°C (n={len(urban)})")
    print(f"  郊区白天LST均值: {rural.mean():.2f}°C (n={len(rural)})")
    print(f"  城乡温差(SUHI): {urban.mean() - rural.mean():.2f}°C")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(urban, bins=30, alpha=0.6, label=f"城区 (n={len(urban)})", color="#d62728")
    ax.hist(rural, bins=30, alpha=0.6, label=f"郊区 (n={len(rural)})", color="#1f77b4")
    ax.axvline(urban.mean(), color="#d62728", linestyle="--", linewidth=1)
    ax.axvline(rural.mean(), color="#1f77b4", linestyle="--", linewidth=1)
    ax.set_xlabel("白天地表温度 (°C)")
    ax.set_ylabel("频数")
    ax.set_title("Q1: 城乡白天地表温度分布对比")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "q1_urban_rural_lst.png"), dpi=150)
    plt.close(fig)
    return {"urban_mean": round(urban.mean(), 2), "rural_mean": round(rural.mean(), 2),
            "suhi": round(urban.mean() - rural.mean(), 2)}


def q2_temporal_variation(df):
    """问题2：地表温度随时间如何变化？"""
    print("\n[Q2] 地表温度时间变化")
    monthly = df.groupby("month")["lst_day"].agg(["mean", "std", "count"]).reset_index()
    print("  月度白天LST统计:")
    for _, r in monthly.iterrows():
        print(f"    {int(r['month'])}月: 均值={r['mean']:.2f}±{r['std']:.2f}°C (n={int(r['count'])})")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(monthly["month"], monthly["mean"], yerr=monthly["std"],
                fmt="o-", capsize=5, color="#ff7f0e")
    ax.set_xlabel("月份")
    ax.set_ylabel("白天地表温度 (°C)")
    ax.set_title("Q2: 月度地表温度变化")
    ax.set_xticks(monthly["month"])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "q2_monthly_lst.png"), dpi=150)
    plt.close(fig)
    return monthly.to_dict("records")


def q3_landcover_effect(df):
    """问题3：不同地类的地表温度有何差异？"""
    print("\n[Q3] 地类与地表温度的关系")
    lc_map = {10: "林地", 20: "灌木", 30: "草地", 40: "耕地", 50: "建成区",
              60: "裸地", 80: "水体", 90: "湿地"}
    df["lc_name"] = df["landcover_code"].map(lc_map).fillna("其他")
    lc_stats = df.groupby("lc_name")["lst_day"].agg(["mean", "std", "count"]).sort_values("mean")
    print("  各地类白天LST均值:")
    for name, r in lc_stats.iterrows():
        print(f"    {name}: {r['mean']:.2f}±{r['std']:.2f}°C (n={int(r['count'])})")

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(lc_stats)))
    ax.bar(lc_stats.index, lc_stats["mean"], yerr=lc_stats["std"], capsize=4, color=colors)
    ax.set_ylabel("白天地表温度 (°C)")
    ax.set_title("Q3: 不同地类的地表温度差异")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "q3_landcover_lst.png"), dpi=150)
    plt.close(fig)
    return lc_stats.reset_index().to_dict("records")


def q4_meteorology_effect(df):
    """问题4：气象条件如何影响热岛强度？"""
    print("\n[Q4] 气象条件对热岛的影响")
    # 计算每个日期的城乡温差作为 SUHI
    daily_suhi = df.groupby("date").apply(
        lambda g: g[g["is_urban"]]["lst_day"].mean() - g[~g["is_urban"]]["lst_day"].mean()
        if g["is_urban"].any() and (~g["is_urban"]).any() else np.nan
    ).reset_index(name="suhi")
    daily_met = df.groupby("date")[["wind_max", "cloud_mean", "precip_sum", "temp_mean"]].mean().reset_index()
    merged = daily_suhi.merge(daily_met, on="date").dropna()

    print(f"  SUHI 与风速相关系数: {merged['suhi'].corr(merged['wind_max']):.3f}")
    print(f"  SUHI 与云量相关系数: {merged['suhi'].corr(merged['cloud_mean']):.3f}")
    print(f"  SUHI 与降水相关系数: {merged['suhi'].corr(merged['precip_sum']):.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, col, label, color in [
        (axes[0], "wind_max", "风速 (km/h)", "#2ca02c"),
        (axes[1], "cloud_mean", "云量 (%)", "#7f7f7f"),
        (axes[2], "precip_sum", "降水 (mm)", "#1f77b4"),
    ]:
        ax.scatter(merged[col], merged["suhi"], alpha=0.5, color=color, s=20)
        z = np.polyfit(merged[col], merged["suhi"], 1)
        xline = np.linspace(merged[col].min(), merged[col].max(), 100)
        ax.plot(xline, np.polyval(z, xline), "r--", linewidth=1)
        ax.set_xlabel(label)
        ax.set_ylabel("SUHI (°C)")
        ax.set_title(f"SUHI vs {label.split(' ')[0]}\nr={merged['suhi'].corr(merged[col]):.3f}")
    fig.suptitle("Q4: 气象条件对热岛强度的影响")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "q4_meteorology_suhi.png"), dpi=150)
    plt.close(fig)
    return {"wind_corr": round(merged["suhi"].corr(merged["wind_max"]), 3),
            "cloud_corr": round(merged["suhi"].corr(merged["cloud_mean"]), 3),
            "precip_corr": round(merged["suhi"].corr(merged["precip_sum"]), 3)}


def q5_elevation_confound(df):
    """问题5：高程对地表温度的混淆效应有多大？"""
    print("\n[Q5] 高程混淆效应")
    valid = df.dropna(subset=["elevation", "lst_day"])
    corr = valid["elevation"].corr(valid["lst_day"])
    print(f"  高程与白天LST相关系数: {corr:.3f}")
    print(f"  高程范围: {valid['elevation'].min():.0f} ~ {valid['elevation'].max():.0f} m")

    # 按高程分组
    valid["elev_bin"] = pd.cut(valid["elevation"], bins=5)
    elev_stats = valid.groupby("elev_bin", observed=True)["lst_day"].agg(["mean", "count"]).reset_index()
    print("  高程分组LST均值:")
    for _, r in elev_stats.iterrows():
        print(f"    {r['elev_bin']}: {r['mean']:.2f}°C (n={int(r['count'])})")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(valid["elevation"], valid["lst_day"], alpha=0.3, s=10, color="#9467bd")
    z = np.polyfit(valid["elevation"], valid["lst_day"], 1)
    xline = np.linspace(valid["elevation"].min(), valid["elevation"].max(), 100)
    ax.plot(xline, np.polyval(z, xline), "r-", linewidth=2, label=f"趋势 (r={corr:.3f})")
    ax.set_xlabel("高程 (m)")
    ax.set_ylabel("白天地表温度 (°C)")
    ax.set_title("Q5: 高程对地表温度的混淆效应")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "q5_elevation_lst.png"), dpi=150)
    plt.close(fig)
    return {"elev_corr": round(corr, 3), "lapse_rate": round(z[0] * 1000, 2)}


def q6_platform_diff(df):
    """问题6：Terra与Aqua的地表温度差异"""
    print("\n[Q6] Terra vs Aqua 平台差异")
    both = df.dropna(subset=["lst_day"]).pivot_table(
        index=["grid_id", "date"], columns="platform", values="lst_day").dropna()
    if len(both) > 0:
        diff = both["MOD11A1"] - both["MYD11A1"]
        print(f"  Terra-Aqua 白天LST差值: 均值={diff.mean():.2f}°C, 标准差={diff.std():.2f}°C")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(diff, bins=30, color="#8c564b", alpha=0.7)
        ax.axvline(diff.mean(), color="red", linestyle="--", label=f"均值={diff.mean():.2f}°C")
        ax.set_xlabel("Terra - Aqua 白天LST差值 (°C)")
        ax.set_ylabel("频数")
        ax.set_title("Q6: Terra与Aqua平台地表温度差异")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "q6_platform_diff.png"), dpi=150)
        plt.close(fig)
        return {"mean_diff": round(diff.mean(), 2), "std_diff": round(diff.std(), 2)}
    return {}


def main():
    print("=" * 60)
    print("探索性数据分析 (EDA)")
    print("=" * 60)
    df = load_data()
    print(f"\n数据集: {len(df)} 条记录, {df['grid_id'].nunique()} 个格点, "
          f"{df['date'].nunique()} 天")

    results = {}
    results["q1"] = q1_spatial_gradient(df)
    results["q2"] = q2_temporal_variation(df)
    results["q3"] = q3_landcover_effect(df)
    results["q4"] = q4_meteorology_effect(df)
    results["q5"] = q5_elevation_confound(df)
    results["q6"] = q6_platform_diff(df)

    # 保存统计结果
    with open(os.path.join(FIG_DIR, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n图表保存在: {FIG_DIR}")


import json

if __name__ == "__main__":
    main()
