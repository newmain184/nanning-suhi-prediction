#!/usr/bin/env python3
"""生成指南三：建模实验报告（DOCX + HTML）。"""
import os
import json
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT_DIR = os.path.join(ROOT, "reports")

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

    title = doc.add_heading("建模实验报告", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.add_run("基于多源卫星与气象数据的南宁地表热岛强度归因与预测").font.size = Pt(12)
    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    info.add_run(f"姓名：{AUTHOR}　　学号：{STUDENT_ID}").font.size = Pt(11)

    results_file = os.path.join(REPORT_DIR, "modeling_results.json")
    with open(results_file, "r", encoding="utf-8") as f:
        R = json.load(f)

    # 一、建模任务与评价方式
    add_heading(doc, "一、建模任务与评价方式", 1)
    add_para(doc, "任务：回归预测——预测格点-日期-平台的白天地表温度（LST）。")
    add_para(doc, "输入特征：地类（one-hot）、高程、NDVI、NDWI、气象（气温/降水/风速/湿度/云量）、空间坐标、平台。")
    add_para(doc, "输出：白天地表温度（°C）。")
    add_para(doc, "评价指标：RMSE、MAE、R²、Bias。")
    add_para(doc, "数据划分：80% 训练 / 20% 测试（随机种子 42）。")

    # 二、模型比较与参数调整
    add_heading(doc, "二、模型比较与参数调整", 1)
    add_heading(doc, "2.1 初始模型比较（默认参数）", 2)
    init = R.get("initial_comparison", {})
    rows = []
    for name, m in init.items():
        rows.append([name, f"{m['rmse']:.4f}", f"{m['mae']:.4f}", f"{m['r2']:.4f}", f"{m['bias']:+.4f}"])
    add_table(doc, ["模型", "RMSE", "MAE", "R²", "Bias"], rows)
    add_para(doc, "随机森林和 XGBoost 表现最优，R² 最高，RMSE 最低。")

    add_heading(doc, "2.2 参数调优", 2)
    tune = R.get("tuning", {})
    tune_rows = []
    for name, m in tune.items():
        params = m.get("params", {})
        tune_rows.append([name, str(params), f"{m['rmse']:.4f}", f"{m['r2']:.4f}"])
    add_table(doc, ["方案", "参数", "RMSE", "R²"], tune_rows)

    # 三、数据方案比较
    add_heading(doc, "三、数据方案比较", 2)
    schemes = R.get("data_schemes", {})
    sch_rows = []
    for name, m in schemes.items():
        sch_rows.append([name, str(m.get("n_samples", "")), f"{m['rmse']:.4f}", f"{m['r2']:.4f}"])
    add_table(doc, ["数据方案", "样本数", "RMSE", "R²"], sch_rows)

    # 四、案例分析与模型改进
    add_heading(doc, "四、案例分析与模型改进", 1)
    cases = R.get("case_analysis", [])
    for c in cases:
        add_para(doc, f"[{c.get('type','')}] 真实={c.get('true',0):.2f}°C, 预测={c.get('pred',0):.2f}°C, 误差={c.get('error',0):.2f}°C", bold=True)

    add_heading(doc, "4.1 模型改进", 2)
    imp = R.get("improvement", {})
    base = imp.get("baseline", {})
    ens = imp.get("ensemble", {})
    add_table(doc, ["方案", "RMSE", "MAE", "R²"], [
        ["基线模型", f"{base.get('rmse',0):.4f}", f"{base.get('mae',0):.4f}", f"{base.get('r2',0):.4f}"],
        ["集成模型(RF+XGB)", f"{ens.get('rmse',0):.4f}", f"{ens.get('mae',0):.4f}", f"{ens.get('r2',0):.4f}"],
    ])

    # 五、稳定性检验与最终测试
    add_heading(doc, "五、稳定性检验与最终测试", 1)
    stab = R.get("stability", [])
    stab_rows = []
    for i, m in enumerate(stab):
        stab_rows.append([f"种子{i+1}", f"{m['rmse']:.4f}", f"{m['mae']:.4f}", f"{m['r2']:.4f}"])
    add_table(doc, ["轮次", "RMSE", "MAE", "R²"], stab_rows)

    add_heading(doc, "5.1 最终测试", 2)
    final = R.get("final_test", {})
    final_rows = []
    for name, m in final.items():
        final_rows.append([name, f"{m['rmse']:.4f}", f"{m['mae']:.4f}", f"{m['r2']:.4f}"])
    add_table(doc, ["方案", "RMSE", "MAE", "R²"], final_rows)

    add_para(doc, "最终方案：随机森林 + XGBoost 集成模型。")
    add_para(doc, "适用范围：南宁研究区 1 km 格点地表温度预测。")
    add_para(doc, "局限：依赖卫星数据可用性，雨季云掩蔽影响大；未考虑短期极端天气事件。")

    out = os.path.join(REPORT_DIR, "建模实验报告.docx")
    doc.save(out)
    print(f"建模实验报告已生成: {out}")
    return out


def generate_html():
    results_file = os.path.join(REPORT_DIR, "modeling_results.json")
    with open(results_file, "r", encoding="utf-8") as f:
        R = json.load(f)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>建模实验报告 - 南宁地表热岛研究</title>
<style>
body{{max-width:920px;margin:0 auto;padding:40px;font-family:"Microsoft YaHei",sans-serif;line-height:1.8;color:#1a1a1a;}}
h1{{text-align:center;border-bottom:3px solid #0b5f8a;padding-bottom:10px;}}
h2{{color:#0b5f8a;border-left:5px solid #0b5f8a;padding-left:10px;margin-top:30px;}}
h3{{color:#243b53;}}
table{{border-collapse:collapse;width:100%;margin:15px 0;}}
th,td{{border:1px solid #d8dee9;padding:8px 12px;text-align:left;}}
th{{background:#f0f4f8;}}
.info{{text-align:center;color:#5b6472;margin:10px 0;}}
</style></head><body>
<h1>建模实验报告</h1>
<p class="info">基于多源卫星与气象数据的南宁地表热岛强度归因与预测</p>
<p class="info">姓名：{AUTHOR}　　学号：{STUDENT_ID}</p>

<h2>一、建模任务与评价方式</h2>
<p>任务：回归预测白天地表温度（LST）。</p>
<p>输入：地类、高程、NDVI/NDWI、气象、坐标、平台。</p>
<p>指标：RMSE, MAE, R², Bias。划分：80/20。</p>

<h2>二、模型比较与参数调整</h2>
<h3>初始比较</h3>
<table><tr><th>模型</th><th>RMSE</th><th>MAE</th><th>R²</th><th>Bias</th></tr>
"""
    for name, m in R.get("initial_comparison", {}).items():
        html += f"<tr><td>{name}</td><td>{m['rmse']:.4f}</td><td>{m['mae']:.4f}</td><td>{m['r2']:.4f}</td><td>{m['bias']:+.4f}</td></tr>\n"
    html += "</table>"

    html += "<h3>参数调优</h3><table><tr><th>方案</th><th>参数</th><th>RMSE</th><th>R²</th></tr>\n"
    for name, m in R.get("tuning", {}).items():
        html += f"<tr><td>{name}</td><td>{m.get('params','')}</td><td>{m['rmse']:.4f}</td><td>{m['r2']:.4f}</td></tr>\n"
    html += "</table>"

    html += "<h2>三、数据方案比较</h2><table><tr><th>方案</th><th>样本数</th><th>RMSE</th><th>R²</th></tr>\n"
    for name, m in R.get("data_schemes", {}).items():
        html += f"<tr><td>{name}</td><td>{m.get('n_samples','')}</td><td>{m['rmse']:.4f}</td><td>{m['r2']:.4f}</td></tr>\n"
    html += "</table>"

    html += "<h2>四、案例分析与模型改进</h2>"
    for c in R.get("case_analysis", []):
        html += f"<p><b>[{c.get('type','')}]</b> 真实={c.get('true',0):.2f}°C, 预测={c.get('pred',0):.2f}°C, 误差={c.get('error',0):.2f}°C</p>\n"

    imp = R.get("improvement", {})
    html += f"""<h3>模型改进</h3>
<table><tr><th>方案</th><th>RMSE</th><th>R²</th></tr>
<tr><td>基线</td><td>{imp.get('baseline',{}).get('rmse',0):.4f}</td><td>{imp.get('baseline',{}).get('r2',0):.4f}</td></tr>
<tr><td>集成(RF+XGB)</td><td>{imp.get('ensemble',{}).get('rmse',0):.4f}</td><td>{imp.get('ensemble',{}).get('r2',0):.4f}</td></tr>
</table>"""

    html += "<h2>五、稳定性检验与最终测试</h2><table><tr><th>轮次</th><th>RMSE</th><th>MAE</th><th>R²</th></tr>\n"
    for i, m in enumerate(R.get("stability", [])):
        html += f"<tr><td>种子{i+1}</td><td>{m['rmse']:.4f}</td><td>{m['mae']:.4f}</td><td>{m['r2']:.4f}</td></tr>\n"
    html += "</table>"

    final = R.get("final_test", {})
    html += "<h3>最终测试</h3><table><tr><th>方案</th><th>RMSE</th><th>MAE</th><th>R²</th></tr>\n"
    for name, m in final.items():
        html += f"<tr><td>{name}</td><td>{m['rmse']:.4f}</td><td>{m['mae']:.4f}</td><td>{m['r2']:.4f}</td></tr>\n"
    html += "</table>"

    html += "<p><b>最终方案：</b>随机森林 + XGBoost 集成模型。</p>"
    html += "<p><b>适用范围：</b>南宁研究区 1 km 格点地表温度预测。</p>"
    html += "</body></html>"

    out = os.path.join(REPORT_DIR, "建模实验报告.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"HTML 报告已生成: {out}")
    return out


if __name__ == "__main__":
    generate_docx()
    generate_html()
