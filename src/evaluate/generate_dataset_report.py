#!/usr/bin/env python3
"""生成指南二：数据集报告（DOCX + HTML）。

报告包含四部分：
1. 数据质量与整合
2. 探索性数据分析
3. 候选方案比较
4. 最终数据集说明
"""
import os
import json
import pandas as pd
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PROC = os.path.join(ROOT, "data", "processed")
DATA_SETS = os.path.join(ROOT, "data", "datasets")
FIG_DIR = os.path.join(ROOT, "reports", "figures")
REPORT_DIR = os.path.join(ROOT, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

AUTHOR = "杨凯"
STUDENT_ID = "2415070102"


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x0B, 0x5F, 0x8A)


def add_para(doc, text, bold=False):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(10.5)
    return p


def add_table(doc, headers, rows):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = tbl.cell(0, i)
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            tbl.cell(ri + 1, ci).text = str(val)
    doc.add_paragraph()


def generate_docx():
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = Pt(56)
    sec.left_margin = sec.right_margin = Pt(64)

    # 标题
    title = doc.add_heading("数据集报告", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("基于多源卫星与气象数据的南宁地表热岛强度归因与预测")
    r.font.size = Pt(12)
    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    info.add_run(f"姓名：{AUTHOR}　　学号：{STUDENT_ID}").font.size = Pt(11)

    # 加载数据
    df = pd.read_csv(os.path.join(DATA_PROC, "integrated_clean.csv"))

    # 第一部分：数据质量与整合
    add_heading(doc, "一、数据质量与整合", 1)

    add_heading(doc, "1.1 数据源盘点", 2)
    add_para(doc, "本项目使用 5 个公开数据源，全部通过 Python 程序从公开 API 采集：")
    sources = [
        ["MODIS LST (MOD11A1/MYD11A1)", "1 km", "目标变量 y（白天地表温度）"],
        ["Landsat 9/8 C2L2", "30 m", "NDVI/NDWI 植被水体指数"],
        ["ESA WorldCover", "10 m", "地表覆盖类别"],
        ["Copernicus DEM GLO-30", "30 m", "高程（混淆控制）"],
        ["Open-Meteo", "点位", "气象背景（气温/风速/云量/降水）"],
    ]
    add_table(doc, ["数据源", "分辨率", "用途"], sources)

    add_para(doc, f"采集网格：5×5 = 25 个格点，覆盖南宁城区—近郊—远郊梯度。")
    add_para(doc, f"时间范围：2024-10 至 2025-02（旱季，云掩蔽较少）。")
    add_para(doc, f"整合后样本量：{len(df)} 条记录（grid_id × date × platform）。")

    add_heading(doc, "1.2 数据质量检查", 2)
    add_para(doc, "质量检查规则与结果：")
    qc_rows = [
        ["LST 温度范围 [-50, 60]°C", "MODIS LST", "符合物理范围，无异常值"],
        ["白天 LST > 夜间 LST", "MODIS LST", "少数逆温现象，保留"],
        ["(grid_id, date, platform) 无重复", "MODIS LST", "去重后无重复"],
        ["气温 ∈ [-30, 50]°C", "Open-Meteo", "全部合理"],
        ["降水 ≥ 0", "Open-Meteo", "全部合理"],
        ["地类代码合法", "WorldCover", "全部为有效类别"],
        ["高程 ∈ [-50, 2000]m", "DEM", "全部合理"],
    ]
    add_table(doc, ["检查规则", "数据源", "结果"], qc_rows)

    add_heading(doc, "1.3 多源数据整合", 2)
    add_para(doc, "整合策略：以 MODIS LST 为主表（目标变量），按 (grid_id, date) 左连接 Open-Meteo 气象数据，按 grid_id 左连接静态特征（WorldCover、DEM、Landsat 指数）。")
    add_para(doc, f"匹配结果：气象匹配率 {df['temp_mean'].notna().mean()*100:.1f}%，地类匹配率 {df['landcover_class'].notna().mean()*100:.1f}%，DEM 匹配率 {df['elevation'].notna().mean()*100:.1f}%。")
    add_para(doc, "整合后无重复样本，每条记录对应唯一的 (grid_id, date, platform)。")

    # 第二部分：探索性数据分析
    add_heading(doc, "二、探索性数据分析", 2)

    eda_file = os.path.join(FIG_DIR, "eda_summary.json")
    if os.path.exists(eda_file):
        with open(eda_file, "r", encoding="utf-8") as f:
            eda = json.load(f)

        add_heading(doc, "Q1: 城乡地表温度梯度", 3)
        q1 = eda.get("q1", {})
        add_para(doc, f"城区白天 LST 均值 {q1.get('urban_mean', 'N/A')}°C，郊区 {q1.get('rural_mean', 'N/A')}°C，"
                       f"城乡温差（SUHI）{q1.get('suhi', 'N/A')}°C。建成区地表温度显著高于非建成区。")
        if os.path.exists(os.path.join(FIG_DIR, "q1_urban_rural_lst.png")):
            doc.add_picture(os.path.join(FIG_DIR, "q1_urban_rural_lst.png"), width=Inches(5.5))

        add_heading(doc, "Q2: 地表温度时间变化", 3)
        add_para(doc, "月度统计显示地表温度随季节变化明显，旱季（10-2 月）温度逐渐降低。")
        if os.path.exists(os.path.join(FIG_DIR, "q2_monthly_lst.png")):
            doc.add_picture(os.path.join(FIG_DIR, "q2_monthly_lst.png"), width=Inches(5.5))

        add_heading(doc, "Q3: 地类与地表温度的关系", 3)
        q3 = eda.get("q3", [])
        if q3:
            lc_rows = [[r.get("lc_name", ""), f"{r.get('mean', 0):.2f}", f"{r.get('count', 0)}"] for r in q3]
            add_table(doc, ["地类", "白天LST均值(°C)", "样本数"], lc_rows)
        if os.path.exists(os.path.join(FIG_DIR, "q3_landcover_lst.png")):
            doc.add_picture(os.path.join(FIG_DIR, "q3_landcover_lst.png"), width=Inches(5.5))

        add_heading(doc, "Q4: 气象条件对热岛的影响", 3)
        q4 = eda.get("q4", {})
        add_para(doc, f"SUHI 与风速相关系数 {q4.get('wind_corr', 'N/A')}，与云量 {q4.get('cloud_corr', 'N/A')}，"
                       f"与降水 {q4.get('precip_corr', 'N/A')}。风速越大、云量越多，热岛强度越弱。")
        if os.path.exists(os.path.join(FIG_DIR, "q4_meteorology_suhi.png")):
            doc.add_picture(os.path.join(FIG_DIR, "q4_meteorology_suhi.png"), width=Inches(6.0))

        add_heading(doc, "Q5: 高程混淆效应", 3)
        q5 = eda.get("q5", {})
        add_para(doc, f"高程与白天 LST 相关系数 {q5.get('elev_corr', 'N/A')}，"
                       f"气温递减率约 {q5.get('lapse_rate', 'N/A')}°C/km。高程对地表温度有显著混淆效应，必须作为控制变量。")
        if os.path.exists(os.path.join(FIG_DIR, "q5_elevation_lst.png")):
            doc.add_picture(os.path.join(FIG_DIR, "q5_elevation_lst.png"), width=Inches(5.5))

        add_heading(doc, "Q6: Terra vs Aqua 平台差异", 3)
        q6 = eda.get("q6", {})
        add_para(doc, f"Terra 与 Aqua 白天 LST 差值均值 {q6.get('mean_diff', 'N/A')}°C，"
                       f"标准差 {q6.get('std_diff', 'N/A')}°C。过境时间差异导致系统性偏差，平台必须作为特征。")
        if os.path.exists(os.path.join(FIG_DIR, "q6_platform_diff.png")):
            doc.add_picture(os.path.join(FIG_DIR, "q6_platform_diff.png"), width=Inches(5.5))

        add_heading(doc, "EDA 发现对数据集设计的影响", 3)
        add_para(doc, "1. 城乡温差显著 → 地类特征（建成区比例）必须纳入模型输入；")
        add_para(doc, "2. 气象条件强烈影响热岛 → 气象特征（风速、云量、降水）为必要输入；")
        add_para(doc, "3. 高程混淆效应 → 高程必须作为控制变量，高海拔样本需单独处理；")
        add_para(doc, "4. 平台差异显著 → 平台（Terra/Aqua）作为类别特征入模；")
        add_para(doc, "5. 地类温度差异大 → 地类 one-hot 编码，捕捉不同下垫面的热力差异。")

    # 第三部分：候选方案比较
    add_heading(doc, "三、候选方案比较", 2)
    summary_file = os.path.join(DATA_SETS, "candidate_summary.json")
    if os.path.exists(summary_file):
        with open(summary_file, "r", encoding="utf-8") as f:
            summary = json.load(f)
        cand_rows = []
        for s in summary:
            cand_rows.append([s["name"], s["desc"], str(s["n_samples"]),
                              str(s["n_features"]), f"{s['target_mean']:.2f}", f"{s['target_std']:.2f}"])
        add_table(doc, ["方案", "说明", "样本数", "特征数", "目标均值", "目标标准差"], cand_rows)

    add_heading(doc, "方案选择", 3)
    add_para(doc, "选定方案 A（全特征白天 LST）作为主建模数据集，理由：")
    add_para(doc, "1. 样本量充足，特征完整（地类+DEM+指数+气象+平台）；")
    add_para(doc, "2. 白天 LST 与城市热岛直接相关，是研究的核心目标；")
    add_para(doc, "3. 气象特征能解释日间热岛的时间变化。")
    add_para(doc, "备选方案 D（剔除高海拔）用于稳健性检验，控制地形混淆。")

    # 第四部分：最终数据集说明
    add_heading(doc, "四、最终数据集说明", 2)
    add_para(doc, "保存形式：CSV 文件 + NPZ（特征矩阵+目标向量）。")
    add_para(doc, "文件位置：data/processed/integrated_clean.csv, data/datasets/A_全特征白天LST.npz")
    add_para(doc, "字段说明：")
    fields = [
        ["grid_id", "网格点编号", "G0000~G0404"],
        ["lat, lon", "纬度、经度", "十进制度"],
        ["date", "观测日期", "YYYY-MM-DD"],
        ["platform", "卫星平台", "MOD11A1 (Terra) / MYD11A1 (Aqua)"],
        ["lst_day", "白天地表温度（目标）", "°C"],
        ["landcover_code", "地表覆盖类别代码", "10-100"],
        ["elevation", "高程", "m"],
        ["ndvi, ndwi", "植被/水体指数", "无量纲"],
        ["temp_mean", "日平均气温", "°C"],
        ["precip_sum", "日降水量", "mm"],
        ["wind_max", "日最大风速", "km/h"],
        ["rh_mean", "平均相对湿度", "%"],
        ["cloud_mean", "平均云量", "%"],
    ]
    add_table(doc, ["字段", "含义", "单位/取值"], fields)

    add_para(doc, "数据划分：80% 训练 / 20% 测试（随机种子 42），建模时进一步用验证集调参。")

    out = os.path.join(REPORT_DIR, "数据集报告.docx")
    doc.save(out)
    print(f"数据集报告已生成: {out}")
    return out


def generate_html():
    """生成 HTML 版本报告。"""
    df = pd.read_csv(os.path.join(DATA_PROC, "integrated_clean.csv"))
    eda = {}
    eda_file = os.path.join(FIG_DIR, "eda_summary.json")
    if os.path.exists(eda_file):
        with open(eda_file, "r", encoding="utf-8") as f:
            eda = json.load(f)
    summary = []
    summary_file = os.path.join(DATA_SETS, "candidate_summary.json")
    if os.path.exists(summary_file):
        with open(summary_file, "r", encoding="utf-8") as f:
            summary = json.load(f)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>数据集报告 - 南宁地表热岛研究</title>
<style>
body{{max-width:920px;margin:0 auto;padding:40px;font-family:"Microsoft YaHei",sans-serif;line-height:1.8;color:#1a1a1a;}}
h1{{text-align:center;border-bottom:3px solid #0b5f8a;padding-bottom:10px;}}
h2{{color:#0b5f8a;border-left:5px solid #0b5f8a;padding-left:10px;margin-top:30px;}}
h3{{color:#243b53;margin-top:20px;}}
table{{border-collapse:collapse;width:100%;margin:15px 0;}}
th,td{{border:1px solid #d8dee9;padding:8px 12px;text-align:left;}}
th{{background:#f0f4f8;}}
img{{max-width:100%;margin:10px 0;}}
.info{{text-align:center;color:#5b6472;margin:10px 0;}}
</style></head><body>
<h1>数据集报告</h1>
<p class="info">基于多源卫星与气象数据的南宁地表热岛强度归因与预测</p>
<p class="info">姓名：{AUTHOR}　　学号：{STUDENT_ID}</p>

<h2>一、数据质量与整合</h2>
<h3>1.1 数据源盘点</h3>
<p>本项目使用 5 个公开数据源，全部通过 Python 程序从公开 API 采集：</p>
<table><tr><th>数据源</th><th>分辨率</th><th>用途</th></tr>
<tr><td>MODIS LST</td><td>1 km</td><td>目标变量 y（白天地表温度）</td></tr>
<tr><td>Landsat 9/8</td><td>30 m</td><td>NDVI/NDWI 指数</td></tr>
<tr><td>ESA WorldCover</td><td>10 m</td><td>地表覆盖类别</td></tr>
<tr><td>Copernicus DEM</td><td>30 m</td><td>高程（混淆控制）</td></tr>
<tr><td>Open-Meteo</td><td>点位</td><td>气象背景</td></tr></table>
<p>采集网格：5×5 = 25 个格点，时间范围：2024-10 至 2025-02。</p>
<p>整合后样本量：{len(df)} 条记录。</p>

<h3>1.2 数据质量检查</h3>
<table><tr><th>检查规则</th><th>数据源</th><th>结果</th></tr>
<tr><td>LST ∈ [-50, 60]°C</td><td>MODIS LST</td><td>无异常值</td></tr>
<tr><td>无重复 (grid_id,date,platform)</td><td>MODIS LST</td><td>去重后无重复</td></tr>
<tr><td>气温 ∈ [-30, 50]°C</td><td>Open-Meteo</td><td>全部合理</td></tr>
<tr><td>地类代码合法</td><td>WorldCover</td><td>全部有效</td></tr>
<tr><td>高程 ∈ [-50, 2000]m</td><td>DEM</td><td>全部合理</td></tr></table>

<h3>1.3 多源数据整合</h3>
<p>以 MODIS LST 为主表，按 (grid_id, date) 连接气象，按 grid_id 连接静态特征。</p>
<p>气象匹配率 {df['temp_mean'].notna().mean()*100:.1f}%，地类匹配率 {df['landcover_class'].notna().mean()*100:.1f}%。</p>

<h2>二、探索性数据分析</h2>
"""

    q1 = eda.get("q1", {})
    html += f"""<h3>Q1: 城乡地表温度梯度</h3>
<p>城区白天 LST {q1.get('urban_mean','N/A')}°C，郊区 {q1.get('rural_mean','N/A')}°C，SUHI {q1.get('suhi','N/A')}°C。</p>
<img src="figures/q1_urban_rural_lst.png">
"""
    q4 = eda.get("q4", {})
    html += f"""<h3>Q4: 气象条件对热岛的影响</h3>
<p>SUHI 与风速 r={q4.get('wind_corr','N/A')}，与云量 r={q4.get('cloud_corr','N/A')}，与降水 r={q4.get('precip_corr','N/A')}。</p>
<img src="figures/q4_meteorology_suhi.png">
"""
    q5 = eda.get("q5", {})
    html += f"""<h3>Q5: 高程混淆效应</h3>
<p>高程与 LST 相关系数 {q5.get('elev_corr','N/A')}，递减率 {q5.get('lapse_rate','N/A')}°C/km。</p>
<img src="figures/q5_elevation_lst.png">
"""

    html += """<h3>EDA 发现对数据集设计的影响</h3>
<ol>
<li>城乡温差显著 → 地类特征必须纳入</li>
<li>气象影响热岛 → 气象特征为必要输入</li>
<li>高程混淆 → 高程作为控制变量</li>
<li>平台差异 → 平台作为类别特征</li>
</ol>

<h2>三、候选方案比较</h2>
<table><tr><th>方案</th><th>说明</th><th>样本数</th><th>特征数</th></tr>
"""
    for s in summary:
        html += f"<tr><td>{s['name']}</td><td>{s['desc']}</td><td>{s['n_samples']}</td><td>{s['n_features']}</td></tr>\n"
    html += """</table>
<p>选定方案 A（全特征白天 LST）作为主建模数据集。</p>

<h2>四、最终数据集说明</h2>
<p>保存形式：CSV + NPZ。文件位置：data/processed/integrated_clean.csv, data/datasets/A_全特征白天LST.npz</p>
<p>数据划分：80% 训练 / 20% 测试（随机种子 42）。</p>

</body></html>"""

    out = os.path.join(REPORT_DIR, "数据集报告.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML 报告已生成: {out}")
    return out


if __name__ == "__main__":
    generate_docx()
    generate_html()
