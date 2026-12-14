#!/usr/bin/env python3
"""数据质量检查与多源整合。

步骤：
1. 盘点各数据源记录数量、覆盖范围、关键字段
2. 检查数据质量（完整性、重复、格式、单位、取值合理性）
3. 整合多源数据，按 (grid_id, date) 键合并
4. 输出统一数据集

输出：data/processed/ 下的 CSV
"""
import pandas as pd
import numpy as np
import os
import json

DATA_RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "raw")
DATA_PROC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "processed")
os.makedirs(DATA_PROC, exist_ok=True)


def inventory():
    """盘点各数据源。"""
    print("=" * 60)
    print("一、数据盘点")
    print("=" * 60)
    summary = {}
    for fn in sorted(os.listdir(DATA_RAW)):
        if not fn.endswith(".csv"):
            continue
        path = os.path.join(DATA_RAW, fn)
        df = pd.read_csv(path)
        summary[fn] = {
            "records": len(df),
            "columns": list(df.columns),
            "date_range": (df["date"].min(), df["date"].max()) if "date" in df.columns else "N/A",
            "null_counts": df.isnull().sum().to_dict(),
        }
        print(f"\n{fn}:")
        print(f"  记录数: {len(df)}")
        print(f"  字段: {list(df.columns)}")
        if "date" in df.columns:
            print(f"  日期范围: {df['date'].min()} ~ {df['date'].max()}")
        print(f"  缺失值:")
        for col, cnt in df.isnull().sum().items():
            if cnt > 0:
                print(f"    {col}: {cnt} ({cnt/len(df)*100:.1f}%)")
    return summary


def quality_check():
    """数据质量检查规则与结果。"""
    print("\n" + "=" * 60)
    print("二、数据质量检查")
    print("=" * 60)

    rules = []

    # MODIS LST
    lst = pd.read_csv(os.path.join(DATA_RAW, "modis_lst.csv"))
    print("\n[MODIS LST]")
    # 规则1: 温度合理范围 [-50, 60]
    day_valid = lst["lst_day"].dropna()
    night_valid = lst["lst_night"].dropna()
    day_out = ((day_valid < -50) | (day_valid > 60)).sum()
    night_out = ((night_valid < -50) | (night_valid > 60)).sum()
    print(f"  规则1: LST ∈ [-50, 60]°C -> 白天异常 {day_out}, 夜间异常 {night_out}")
    rules.append({"source": "MODIS LST", "rule": "LST ∈ [-50, 60]°C",
                  "day_anomaly": int(day_out), "night_anomaly": int(night_out)})

    # 规则2: 白天 > 夜间（物理上通常成立，除逆温外）
    both = lst.dropna(subset=["lst_day", "lst_night"])
    inversion = (both["lst_day"] < both["lst_night"]).sum()
    print(f"  规则2: 白天LST > 夜间LST -> 逆温 {inversion}/{len(both)} ({inversion/max(len(both),1)*100:.1f}%)")
    rules.append({"source": "MODIS LST", "rule": "day > night (inversion check)",
                  "inversions": int(inversion), "total": int(len(both))})

    # 规则3: 重复记录
    dup = lst.duplicated(subset=["grid_id", "date", "platform"]).sum()
    print(f"  规则3: (grid_id, date, platform) 重复 -> {dup} 条")
    rules.append({"source": "MODIS LST", "rule": "no duplicate (grid_id,date,platform)",
                  "duplicates": int(dup)})

    # Open-Meteo
    met = pd.read_csv(os.path.join(DATA_RAW, "openmeteo.csv"))
    print("\n[Open-Meteo]")
    print(f"  规则1: 气温 ∈ [-30, 50]°C -> 异常 {((met['temp_mean'] < -30) | (met['temp_mean'] > 50)).sum()}")
    print(f"  规则2: 降水 ≥ 0 -> 异常 {(met['precip_sum'] < 0).sum()}")
    print(f"  规则3: 风速 ≥ 0 -> 异常 {(met['wind_max'] < 0).sum()}")
    print(f"  规则4: 云量 ∈ [0, 100] -> 异常 {((met['cloud_mean'] < 0) | (met['cloud_mean'] > 100)).sum()}")

    # WorldCover
    wc = pd.read_csv(os.path.join(DATA_RAW, "worldcover.csv"))
    print("\n[WorldCover]")
    valid_codes = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
    invalid = ~wc["landcover_code"].isin(valid_codes)
    print(f"  规则1: 地类代码合法 -> 异常 {invalid.sum()}")

    # DEM
    dem = pd.read_csv(os.path.join(DATA_RAW, "dem.csv"))
    print("\n[DEM]")
    print(f"  规则1: 高程 ∈ [-50, 2000]m -> 异常 {((dem['elevation'] < -50) | (dem['elevation'] > 2000)).sum()}")

    return rules


def integrate():
    """整合多源数据。"""
    print("\n" + "=" * 60)
    print("三、多源数据整合")
    print("=" * 60)

    lst = pd.read_csv(os.path.join(DATA_RAW, "modis_lst.csv"))
    met = pd.read_csv(os.path.join(DATA_RAW, "openmeteo.csv"))
    wc = pd.read_csv(os.path.join(DATA_RAW, "worldcover.csv"))
    dem = pd.read_csv(os.path.join(DATA_RAW, "dem.csv"))
    landsat = pd.read_csv(os.path.join(DATA_RAW, "landsat_index.csv"))

    print(f"\n输入记录数: LST={len(lst)}, 气象={len(met)}, 地类={len(wc)}, DEM={len(dem)}, Landsat={len(landsat)}")

    # 以 LST 为主表（目标变量），左连接其他数据源
    # 静态特征（地类、DEM、Landsat指数）按 grid_id 合并
    static = wc.merge(dem, on=["grid_id", "lat", "lon"], how="outer")
    static = static.merge(landsat[["grid_id", "ndvi", "ndwi"]], on="grid_id", how="left")

    # 动态特征（气象）按 (grid_id, date) 合并
    df = lst.merge(met, on=["grid_id", "date"], how="left")
    df = df.merge(static, on=["grid_id", "lat", "lon"], how="left")

    print(f"\n整合后记录数: {len(df)}")
    print(f"  匹配气象成功: {df['temp_mean'].notna().sum()}/{len(df)}")
    print(f"  匹配地类成功: {df['landcover_class'].notna().sum()}/{len(df)}")
    print(f"  匹配DEM成功: {df['elevation'].notna().sum()}/{len(df)}")

    # 检查合并后是否产生重复样本
    dup = df.duplicated(subset=["grid_id", "date", "platform"]).sum()
    print(f"  合并后重复样本: {dup}")

    # 展示一条整合后的样本
    sample = df.dropna(subset=["lst_day"]).iloc[0]
    print(f"\n整合样本示例 (grid_id={sample['grid_id']}, date={sample['date']}, platform={sample['platform']}):")
    for col in df.columns:
        print(f"  {col}: {sample[col]}")

    # 保存
    out = os.path.join(DATA_PROC, "integrated_full.csv")
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"\n保存: {out} ({len(df)} 条)")
    return df


def clean(df):
    """数据清洗：剔除异常、处理缺失。"""
    print("\n" + "=" * 60)
    print("四、数据清洗")
    print("=" * 60)

    before = len(df)
    # 1. 剔除 LST 全空的记录（无目标变量）
    df = df.dropna(subset=["lst_day", "lst_night"], how="all")
    print(f"  剔除无LST记录: {before} -> {len(df)}")

    # 2. 剔除温度异常值
    df = df[(df["lst_day"].isna() | ((df["lst_day"] >= -50) & (df["lst_day"] <= 60)))]
    df = df[(df["lst_night"].isna() | ((df["lst_night"] >= -50) & (df["lst_night"] <= 60)))]
    print(f"  剔除温度异常: {len(df)}")

    # 3. 去重
    df = df.drop_duplicates(subset=["grid_id", "date", "platform"])
    print(f"  去重后: {len(df)}")

    out = os.path.join(DATA_PROC, "integrated_clean.csv")
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"  保存: {out}")
    return df


def main():
    inventory()
    rules = quality_check()
    df = integrate()
    df = clean(df)
    print("\n" + "=" * 60)
    print("数据整合完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
