#!/usr/bin/env python3
"""高效数据采集：优化瓦片读取缓存。

优化点：
- 每个 MODIS 影像只签名一次、读头一次
- 瓦片数据缓存，同一瓦片提取所有网格点
- 旱季数据 (2024-10 ~ 2025-02)，云掩蔽少
"""
import json
import math
import struct
import urllib.parse
import urllib.request
import zlib
import csv
import time
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

UA = "nanning-suhi-research/1.0 (course project)"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"

LAT_CENTER, LON_CENTER = 22.817, 108.366
GRID_N = 5
LAT_RANGE = 0.4
LON_RANGE = 0.4
R_EARTH = 6371007.181

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "raw")
os.makedirs(DATA_DIR, exist_ok=True)


def grid_points():
    points = []
    for i in range(GRID_N):
        for j in range(GRID_N):
            lat = LAT_CENTER + (i - (GRID_N - 1) / 2) * (LAT_RANGE / (GRID_N - 1))
            lon = LON_CENTER + (j - (GRID_N - 1) / 2) * (LON_RANGE / (GRID_N - 1))
            points.append((f"G{i:02d}{j:02d}", lat, lon))
    return points


def get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout).read()


def post(url, payload, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
        headers={"User-Agent": UA, "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def search(collection, datetime_range, query=None, limit=500):
    payload = {"collections": [collection],
               "bbox": [LON_CENTER - LON_RANGE, LAT_CENTER - LAT_RANGE,
                        LON_CENTER + LON_RANGE, LAT_CENTER + LAT_RANGE],
               "datetime": datetime_range, "limit": limit}
    if query:
        payload["query"] = query
    return post(f"{STAC}/search", payload)


def sign(href):
    url = f"{SIGN}?href={urllib.parse.quote(href, safe='')}"
    return json.loads(get(url))["href"]


def range_read(signed_url, offset, length, timeout=60):
    req = urllib.request.Request(signed_url,
        headers={"User-Agent": UA, "Range": f"bytes={offset}-{offset + length - 1}"})
    return urllib.request.urlopen(req, timeout=timeout).read()


IFD_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 11: 4, 12: 8, 16: 8}


def read_tiff_ifd(url):
    header = range_read(url, 0, 16)
    bo = "<" if header[:2] == b"II" else ">"
    ifd_off = struct.unpack(bo + "I", header[4:8])[0]
    ifd = range_read(url, ifd_off, 2 + 12 * 64)
    n = struct.unpack(bo + "H", ifd[:2])[0]
    tags = {}
    for i in range(n):
        e = ifd[2 + 12 * i: 2 + 12 * i + 12]
        tag, typ, cnt = struct.unpack(bo + "HHI", e[:8])
        size = IFD_TYPE_SIZE.get(typ, 4)
        total = cnt * size
        raw = e[8:12]
        if total <= 4:
            data = raw[:total]
        else:
            data = range_read(url, struct.unpack(bo + "I", raw)[0], total)
        if typ == 3:
            tags[tag] = struct.unpack(bo + "%dH" % cnt, data)
        elif typ == 4:
            tags[tag] = struct.unpack(bo + "%dI" % cnt, data)
        elif typ == 12:
            tags[tag] = struct.unpack(bo + "%dd" % cnt, data)
        elif typ == 2:
            tags[tag] = data.decode("ascii", "replace")
    return bo, tags


def modis_pixel_colrow(tags, lat, lon):
    scale = tags[33550]
    tie = tags[33922]
    x = R_EARTH * math.radians(lon) * math.cos(math.radians(lat))
    y = R_EARTH * math.radians(lat)
    col = (x - tie[3]) / scale[0]
    row = (tie[4] - y) / scale[1]
    return int(col), int(row)


def process_modis_item(args):
    """处理单个 MODIS 影像（线程函数）。"""
    item, points, date, sat = args
    results = []
    for band in ["LST_Day_1km", "LST_Night_1km"]:
        try:
            url = sign(item["assets"][band]["href"])
            bo, tags = read_tiff_ifd(url)
            width, height = tags[256][0], tags[257][0]
            tw, th = tags[322][0], tags[323][0]
            across = (width + tw - 1) // tw
            offsets, counts = tags[324], tags[325]

            tile_cache = {}
            point_results = {}
            for grid_id, lat, lon in points:
                col, row = modis_pixel_colrow(tags, lat, lon)
                if not (0 <= col < width and 0 <= row < height):
                    point_results[grid_id] = None
                    continue
                ti = (row // th) * across + (col // tw)
                if ti not in tile_cache:
                    try:
                        tile_cache[ti] = zlib.decompress(range_read(url, offsets[ti], counts[ti]))
                    except Exception:
                        tile_cache[ti] = None
                if tile_cache[ti] is not None:
                    tile = tile_cache[ti]
                    p = (row % th) * tw + (col % tw)
                    raw = struct.unpack(bo + "H", tile[2 * p: 2 * p + 2])[0]
                    point_results[grid_id] = None if raw == 0 else raw * 0.02 - 273.15
                else:
                    point_results[grid_id] = None

            for grid_id, lat, lon in points:
                val = point_results.get(grid_id)
                results.append({
                    "grid_id": grid_id, "lat": round(lat, 4), "lon": round(lon, 4),
                    "date": date, "platform": sat,
                    "lst_day": round(val, 2) if band == "LST_Day_1km" and val is not None else None,
                    "lst_night": round(val, 2) if band == "LST_Night_1km" and val is not None else None,
                })
        except Exception:
            pass
    return results


def acquire_modis_lst_fast(points, start="2024-11-01", end="2024-12-31"):
    """高效采集 MODIS LST：瓦片缓存 + 多线程。"""
    print(f"\n[1] 采集 MODIS LST ({start} ~ {end})")
    rng = f"{start}T00:00:00Z/{end}T23:59:59Z"
    fc = search("modis-11A1-061", rng, limit=500)
    feats = fc.get("features", [])
    print(f"  检索到 {len(feats)} 景影像")

    by_date = defaultdict(dict)
    for f in feats:
        d = f["properties"]["start_datetime"][:10]
        sat = f["id"].split(".")[0]
        by_date[d][sat] = f

    dates = sorted(by_date.keys())
    print(f"  共 {len(dates)} 天有数据")

    # 构建任务列表
    tasks = []
    for d in dates:
        for sat, item in by_date[d].items():
            tasks.append((item, points, d, sat))

    records = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_modis_item, t): t for t in tasks}
        done = 0
        for future in as_completed(futures):
            records.extend(future.result())
            done += 1
            if done % 20 == 0:
                print(f"  进度 {done}/{len(tasks)} 影像, 已采集 {len(records)} 条, 耗时 {time.time()-t0:.0f}s")

    # 合并同一天同一平台白天和夜间到一行
    merged = {}
    for r in records:
        key = (r["grid_id"], r["date"], r["platform"])
        if key not in merged:
            merged[key] = {**r}
        else:
            if r.get("lst_day") is not None:
                merged[key]["lst_day"] = r["lst_day"]
            if r.get("lst_night") is not None:
                merged[key]["lst_night"] = r["lst_night"]

    final = list(merged.values())
    out = os.path.join(DATA_DIR, "modis_lst.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["grid_id", "lat", "lon", "date", "platform", "lst_day", "lst_night"])
        w.writeheader()
        w.writerows(final)
    print(f"  -> {out} ({len(final)} 条记录, 耗时 {time.time()-t0:.0f}s)")
    return final


def acquire_openmeteo(points, start="2024-10-01", end="2025-02-28"):
    """采集 Open-Meteo 气象数据。"""
    print(f"\n[2] 采集 Open-Meteo 气象数据 ({start} ~ {end})")
    records = []
    for grid_id, lat, lon in points:
        try:
            url = (f"https://archive-api.open-meteo.com/v1/archive?"
                   f"latitude={lat}&longitude={lon}"
                   f"&start_date={start}&end_date={end}"
                   f"&daily=temperature_2m_mean,precipitation_sum,wind_speed_10m_max,"
                   f"relative_humidity_2m_mean,cloud_cover_mean&timezone=Asia/Shanghai")
            d = json.loads(get(url, timeout=30))
            daily = d["daily"]
            for i, dt in enumerate(daily["time"]):
                records.append({
                    "grid_id": grid_id, "date": dt,
                    "temp_mean": daily["temperature_2m_mean"][i],
                    "precip_sum": daily["precipitation_sum"][i],
                    "wind_max": daily["wind_speed_10m_max"][i],
                    "rh_mean": daily["relative_humidity_2m_mean"][i],
                    "cloud_mean": daily["cloud_cover_mean"][i],
                })
        except Exception as e:
            print(f"    {grid_id} 失败: {e}")

    out = os.path.join(DATA_DIR, "openmeteo.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(f"  -> {out} ({len(records)} 条记录)")
    return records


def sample_cog_batch(signed_url, points, is_float=False):
    """批量读取 COG 多像元值（IFD 只读一次，瓦片缓存）。"""
    try:
        bo, tags = read_tiff_ifd(signed_url)
        width, height = tags[256][0], tags[257][0]
        tw, th = tags[322][0], tags[323][0]
        across = (width + tw - 1) // tw
        offsets, counts = tags[324], tags[325]
        tie = tags[33922]
        scale = tags[33550]

        results = {}
        tile_cache = {}
        for grid_id, lat, lon in points:
            col = int((lon - tie[3]) / scale[0])
            row = int((tie[4] - lat) / scale[1])
            if not (0 <= col < width and 0 <= row < height):
                results[grid_id] = None
                continue
            ti = (row // th) * across + (col // tw)
            if ti not in tile_cache:
                try:
                    tile_cache[ti] = zlib.decompress(range_read(signed_url, offsets[ti], counts[ti]))
                except Exception:
                    tile_cache[ti] = None
            if tile_cache[ti] is not None:
                tile = tile_cache[ti]
                p = (row % th) * tw + (col % tw)
                if is_float:
                    results[grid_id] = struct.unpack(bo + "f", tile[4 * p: 4 * p + 4])[0]
                else:
                    results[grid_id] = tile[p]
            else:
                results[grid_id] = None
        return results
    except Exception:
        return {p[0]: None for p in points}


def acquire_worldcover(points):
    """采集 WorldCover 地类。"""
    print("\n[3] 采集 ESA WorldCover 地表覆盖")
    wc_classes = {10: "tree", 20: "shrub", 30: "grass", 40: "cropland",
                  50: "builtup", 60: "bare", 70: "snow", 80: "water",
                  90: "wetland", 95: "mangrove", 100: "moss"}
    fc = search("esa-worldcover", "2021-01-01T00:00:00Z/2021-12-31T23:59:59Z", limit=5)
    items = fc.get("features", [])
    if not items:
        print("  未找到 WorldCover 数据")
        return []
    item = items[0]
    signed = sign(item["assets"]["map"]["href"])
    vals = sample_cog_batch(signed, points, is_float=False)
    records = []
    for grid_id, lat, lon in points:
        val = vals.get(grid_id)
        records.append({
            "grid_id": grid_id, "lat": round(lat, 4), "lon": round(lon, 4),
            "landcover_class": wc_classes.get(val, "unknown") if val is not None else None,
            "landcover_code": val,
        })
    out = os.path.join(DATA_DIR, "worldcover.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(f"  -> {out} ({len(records)} 条记录)")
    return records


def acquire_dem(points):
    """采集 DEM 高程。"""
    print("\n[4] 采集 Copernicus DEM GLO-30 高程")
    fc = search("cop-dem-glo-30", "2021-01-01T00:00:00Z/2021-12-31T23:59:59Z", limit=10)
    items = fc.get("features", [])
    if not items:
        print("  未找到 DEM 数据")
        return []
    signed_urls = [sign(it["assets"]["data"]["href"]) for it in items]
    all_vals = [sample_cog_batch(s, points, is_float=True) for s in signed_urls]
    records = []
    for grid_id, lat, lon in points:
        elev = None
        for vals in all_vals:
            val = vals.get(grid_id)
            if val is not None and val > -1000:
                elev = val
                break
        records.append({
            "grid_id": grid_id, "lat": round(lat, 4), "lon": round(lon, 4),
            "elevation": round(elev, 1) if elev is not None else None,
        })
    out = os.path.join(DATA_DIR, "dem.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(f"  -> {out} ({len(records)} 条记录)")
    return records


def acquire_landsat_index(points, start="2024-10-01", end="2025-02-28"):
    """采集 Landsat 指数（uint16，需应用 scale/offset）。"""
    print(f"\n[5] 采集 Landsat 9/8 指数 ({start} ~ {end})")
    fc = search("landsat-c2-l2", f"{start}T00:00:00Z/{end}T23:59:59Z",
                query={"eo:cloud_cover": {"lt": 20}}, limit=100)
    items = fc.get("features", [])
    print(f"  云量<20% 共 {len(items)} 景")
    if not items:
        print("  无可用 Landsat 影像")
        return []

    best_item = max(items, key=lambda x: x["properties"]["datetime"])
    # Landsat C2L2 反射率波段: uint16, scale=2.75e-05, offset=-0.2, nodata=0
    scale = 2.75e-05
    offset = -0.2
    signed_nir = sign(best_item["assets"]["nir08"]["href"])
    signed_red = sign(best_item["assets"]["red"]["href"])
    signed_green = sign(best_item["assets"]["green"]["href"])
    # 读取为 uint16，然后应用 scale/offset
    nir_raw = sample_cog_batch(signed_nir, points, is_float=False)
    red_raw = sample_cog_batch(signed_red, points, is_float=False)
    green_raw = sample_cog_batch(signed_green, points, is_float=False)

    records = []
    for grid_id, lat, lon in points:
        nir_dn = nir_raw.get(grid_id)
        red_dn = red_raw.get(grid_id)
        green_dn = green_raw.get(grid_id)
        nir = nir_dn * scale + offset if nir_dn and nir_dn > 0 else None
        red = red_dn * scale + offset if red_dn and red_dn > 0 else None
        green = green_dn * scale + offset if green_dn and green_dn > 0 else None
        ndvi = (nir - red) / (nir + red) if nir and red and (nir + red) != 0 else None
        ndwi = (green - nir) / (green + nir) if green and nir and (green + nir) != 0 else None
        records.append({
            "grid_id": grid_id, "lat": round(lat, 4), "lon": round(lon, 4),
            "ndvi": round(ndvi, 4) if ndvi is not None else None,
            "ndwi": round(ndwi, 4) if ndwi is not None else None,
            "landsat_date": best_item["properties"]["datetime"][:10],
        })
    out = os.path.join(DATA_DIR, "landsat_index.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(f"  -> {out} ({len(records)} 条记录)")
    return records


def main():
    print("=" * 72)
    print("高效数据采集 — 南宁地表热岛研究")
    print("=" * 72)
    t0 = time.time()
    points = grid_points()
    print(f"\n网格点: {len(points)} 个")

    acquire_openmeteo(points)
    acquire_worldcover(points)
    acquire_dem(points)
    acquire_landsat_index(points)
    acquire_modis_lst_fast(points)  # MODIS 放最后，最慢

    print(f"\n全部采集完成，总耗时 {time.time() - t0:.0f} 秒")


if __name__ == "__main__":
    main()
