#!/usr/bin/env python3
"""Render the user's Mip-NeRF360 measurements in the reference table style.

All numbers come from the user's second screenshot. The first screenshot is
only a layout reference; no paper measurements or reference numbers are copied.
Run with the project's scientific Python environment (Matplotlib required).
"""
from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
STEM = "mipnerf_comparison"
COLS = [f"{metric}_{views}" for views in (12, 24)
        for metric in ("psnr", "ssim", "lpips")]
COLORS = {1: "#FFC2C2", 2: "#FFDFC0", 3: "#FFFFB8"}


def read_data():
    with (HERE / f"{STEM}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["method"] for row in rows] == ["3DGS", "CoR-GS", "FastGS", "DropGaussian", "Ours"]
    assert all(None not in row and all(row[col] for col in COLS) for row in rows)
    ranks = {}
    for col in COLS:
        distinct = sorted({Decimal(row[col]) for row in rows}, reverse=not col.startswith("lpips"))
        ranks[col] = {value: i+1 for i, value in enumerate(distinct)}
    return rows, ranks


def rank_of(row, col, ranks):
    return ranks[col][Decimal(row[col])]


def render(rows, ranks):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(12, 3.7), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1200)
    ax.set_ylim(370, 0)
    ax.axis("off")
    left, right, start = 30, 1170, 270
    cw = (right-start)/6
    centers = [135+i*32 for i in range(5)]

    def text(x, y, value, size=17, **kwargs):
        kwargs.setdefault("ha", "center")
        return ax.text(x, y, value, fontsize=size, va="center", **kwargs)

    def hline(y, weight, x1=left, x2=right, color="black"):
        ax.plot([x1, x2], [y, y], color=color, linewidth=weight, solid_capstyle="butt")

    hline(10, 1.8)
    text(150, 58, "Methods", 19)
    for group, views in enumerate((12, 24)):
        xl = start + group*3*cw
        text(xl+1.5*cw, 34, f"{views}-view", 19)
        hline(56, .7, xl+18, xl+3*cw-18, "#444444")
        for j, label in enumerate(("PSNR (↑)", "SSIM (↑)", "LPIPS (↓)")):
            text(xl+(j+.5)*cw, 80, label)
    hline(107, 1.1)
    for row, y in zip(rows, centers):
        text(62, y, row["method"], 18, ha="left")
        for j, col in enumerate(COLS):
            rank = rank_of(row, col, ranks)
            if rank in COLORS:
                ax.add_patch(Rectangle((start+j*cw, y-16), cw, 32,
                                       facecolor=COLORS[rank], edgecolor="none"))
            # Keep the screenshot precision, notably CoR-GS's PSNR 23.743.
            text(start+(j+.5)*cw, y, row[col], 18)
    for x in (start, start+3*cw):
        ax.plot([x, x], [119, 279], color="black", linewidth=.65)
    hline(287, 1.8)
    text(30, 310, "Table 2. Sparse-view synthesis on Mip-NeRF360. Red, orange, and yellow", 14, ha="left")
    text(30, 336, "mark the best, second-best, and third-best results, respectively.", 14, ha="left")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"{STEM}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def latex(rows, ranks):
    lines = [
        "% Generated from mipnerf_comparison.csv; preserve source precision.",
        "% Requires booktabs, multirow, graphicx, xcolor, colortbl.",
        "% Add \\usepackage{colortbl} and \\usepackage{multirow} if not already loaded.",
        r"\begin{table}[t]",
        r"\centering",
        r"\begingroup",
        r"\definecolor{mipbest}{HTML}{FFC2C2}",
        r"\definecolor{mipsecond}{HTML}{FFDFC0}",
        r"\definecolor{mipthird}{HTML}{FFFFB8}",
        r"\setlength{\tabcolsep}{6pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{l|ccc|ccc}",
        r"\toprule",
        r"\multicolumn{1}{c}{\multirow{2}{*}{Methods}} & \multicolumn{3}{c}{12-view} & \multicolumn{3}{c}{24-view} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r" & PSNR ($\uparrow$) & SSIM ($\uparrow$) & LPIPS ($\downarrow$) & PSNR ($\uparrow$) & SSIM ($\uparrow$) & LPIPS ($\downarrow$) \\",
        r"\midrule",
    ]
    colors = {1: "mipbest", 2: "mipsecond", 3: "mipthird"}
    for row in rows:
        cells = [row["method"]]
        for col in COLS:
            rank = rank_of(row, col, ranks)
            prefix = r"\cellcolor{" + colors[rank] + "}" if rank in colors else ""
            cells.append(prefix+row[col])
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}%", "}", r"\endgroup",
        r"\caption{Sparse-view synthesis on Mip-NeRF360. Red, orange, and yellow mark the best, second-best, and third-best results, respectively.}",
        r"\label{tab:mipnerf_comparison}", r"\end{table}",
    ])
    (HERE / f"{STEM}.tex").write_text("\n".join(lines)+"\n")


def main():
    rows, ranks = read_data()
    render(rows, ranks)
    latex(rows, ranks)
    metadata = {
        "source": "All 30 values were transcribed from the user's second Mip-NeRF360 screenshot. The first image supplies only the formatting reference.",
        "no_reference_measurements_retained": True,
        "reference_numbers": "Omitted: reference numbering in the reference paper does not transfer to the user's manuscript.",
        "precision_policy": "Preserve every supplied numeric string, including CoR-GS 24-view PSNR 23.743. No rounding or inferred precision.",
        "ranking_policy": "Top three distinct values, ties same rank/color, computed in decimal arithmetic. PSNR/SSIM descending, LPIPS ascending.",
        "highlight_colors": COLORS,
        "protocol_note": "This is a transcription/typesetting task; experimental protocol matching was not independently audited.",
        "top_three": {col: [{"rank": rank, "value": str(value),
                              "methods": [row["method"] for row in rows if Decimal(row[col])==value]}
                             for value, rank in ranks[col].items() if rank<=3]
                      for col in COLS},
        "reproduce": "python article/tables/mipnerf/build_mipnerf_comparison.py",
    }
    (HERE / f"{STEM}.provenance.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps({"directory":str(HERE), "methods":len(rows), "measurements":len(rows)*len(COLS),
                      "formats":["png", "pdf", "svg", "tex", "csv", "provenance.json"]}, indent=2))


if __name__ == "__main__":
    main()
