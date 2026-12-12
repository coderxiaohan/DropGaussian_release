#!/usr/bin/env python3
"""Typeset the user-supplied LLFF table; never infer missing measurements.

Sources are the two screenshots supplied in chat. NeRF data is reported data;
all Gaussian rows are the user's experimental results, not the paper's rows.
Run in the existing scientific Python environment (Matplotlib required).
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
STEM = "llff_comparison"
COLS = [f"{metric}_{views}" for views in (3, 6, 9)
        for metric in ("psnr", "ssim", "lpips")]
COLORS = {1: "#FFC2C2", 2: "#FFDFC0", 3: "#FFFFB8"}


def read_data():
    with (HERE / f"{STEM}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10 and all(None not in row for row in rows)
    assert [r["family"] for r in rows] == ["NeRF-based"]*5 + ["3DGS-based"]*5
    assert sum(not row[col] for row in rows for col in COLS) == 6
    ranks = {}
    for col in COLS:
        values = sorted({Decimal(row[col]) for row in rows if row[col]},
                        reverse=not col.startswith("lpips"))
        ranks[col] = {value: i+1 for i, value in enumerate(values)}
    return rows, ranks


def value_text(row, col):
    if not row[col]:
        return "-"
    digits = 2 if col.startswith("psnr") else 3
    return f"{Decimal(row[col]):.{digits}f}"


def rank_of(row, col, ranks):
    return ranks[col][Decimal(row[col])] if row[col] else None


def render(rows, ranks):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(16, 5.3), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1600)
    ax.set_ylim(530, 0)
    ax.axis("off")
    left, right, start = 30, 1570, 320
    cw = (right-start)/9
    centers = [138+i*29 for i in range(5)] + [301+i*29 for i in range(5)]

    def text(x, y, label, size=17, **kwargs):
        kwargs.setdefault("ha", "center")
        return ax.text(x, y, label, fontsize=size, va="center", **kwargs)

    def hline(y, weight, x1=left, x2=right, color="black"):
        ax.plot([x1, x2], [y, y], color=color, linewidth=weight, solid_capstyle="butt")

    # Full-width rules and grouped metric headers follow the reference table.
    hline(10, 1.8)
    text(186, 58, "Methods", 19)
    for group, views in enumerate((3, 6, 9)):
        xl = start+group*3*cw
        text(xl+1.5*cw, 34, f"{views}-view", 19)
        hline(56, .7, xl+18, xl+3*cw-18, "#444444")
        for j, label in enumerate(("PSNR (↑)", "SSIM (↑)", "LPIPS (↓)")):
            text(xl+(j+.5)*cw, 80, label, 17)
    hline(105, .9)
    hline(113, 1.5)

    # Dense ranking: ties share colors; missing entries receive no ranking.
    for row, y in zip(rows, centers):
        for j, col in enumerate(COLS):
            rank = rank_of(row, col, ranks)
            if rank in COLORS:
                ax.add_patch(Rectangle((start+j*cw, y-14.5), cw, 29,
                                       facecolor=COLORS[rank], edgecolor="none"))
            text(start+(j+.5)*cw, y, value_text(row, col), 18)
        text(104, y, row["method"], 18, ha="left")
    # Category text is rotated like the reference, not a data column.
    text(58, (centers[0]+centers[4])/2, "NeRF-based", 18, rotation=90)
    text(58, (centers[5]+centers[9])/2, "3DGS-based", 18, rotation=90)
    hline(277, 1.1)
    hline(440, 1.8)
    for x in (start, start+3*cw, start+6*cw):
        for ya, yb in ((123.5, 268.5), (286.5, 431.5)):
            ax.plot([x, x], [ya, yb], color="black", linewidth=.65)

    text(30, 465, "Table 1. Sparse-view synthesis on LLFF. Red, orange, and yellow",
         14, ha="left")
    text(30, 491, "mark the best, second-best, and third-best results, respectively.",
         14, ha="left")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"{STEM}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def latex(rows, ranks):
    lines = [
        "% Generated from llff_comparison.csv; do not edit metrics here.",
        "% Requires booktabs, multirow, graphicx, xcolor, colortbl.",
        "% Add \\usepackage{colortbl} and \\usepackage{multirow} if not already loaded.",
        "% Data sources are documented in llff_comparison.provenance.json.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\begingroup",
        r"\definecolor{llffbest}{HTML}{FFC2C2}",
        r"\definecolor{llffsecond}{HTML}{FFDFC0}",
        r"\definecolor{llffthird}{HTML}{FFFFB8}",
        r"\setlength{\tabcolsep}{5pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{cl|ccc|ccc|ccc}",
        r"\toprule",
        r"\multicolumn{2}{c}{\multirow{2}{*}{Methods}} & \multicolumn{3}{c}{3-view} & \multicolumn{3}{c}{6-view} & \multicolumn{3}{c}{9-view} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"\multicolumn{2}{c}{} & PSNR ($\uparrow$) & SSIM ($\uparrow$) & LPIPS ($\downarrow$) & PSNR ($\uparrow$) & SSIM ($\uparrow$) & LPIPS ($\downarrow$) & PSNR ($\uparrow$) & SSIM ($\uparrow$) & LPIPS ($\downarrow$) \\",
        r"\midrule",
        r"\midrule",
    ]
    names = {1: "llffbest", 2: "llffsecond", 3: "llffthird"}
    for i, row in enumerate(rows):
        if i == 5:
            lines.append(r"\midrule")
        family = (r"\multirow{5}{*}{\rotatebox{90}{" + row["family"] + "}}") if i in (0, 5) else ""
        cells = [family, row["method"]]
        for col in COLS:
            rank = rank_of(row, col, ranks)
            prefix = r"\cellcolor{" + names[rank] + "}" if rank in names else ""
            cells.append(prefix + value_text(row, col))
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        "}",
        r"\endgroup",
        r"\caption{Sparse-view synthesis on LLFF. Red, orange, and yellow mark the best, second-best, and third-best results, respectively.}",
        r"\label{tab:llff_comparison}",
        r"\end{table*}",
    ])
    (HERE / f"{STEM}.tex").write_text("\n".join(lines)+"\n")


def main():
    rows, ranks = read_data()
    render(rows, ranks)
    latex(rows, ranks)
    provenance = {
        "sources": "The two user-provided LLFF screenshots in the conversation; no new evaluation or external retrieval.",
        "nerf_rows": "Only the five NeRF rows from the DropGaussian paper screenshot.",
        "gaussian_rows": "Only the five rows from the user's experimental screenshot; no 3DGS paper values retained.",
        "reference_numbers": "Omitted: reference numbering in the source paper is not valid in the current manuscript.",
        "protocol_note": "This typesetting task does not establish identical splits, image resolution, preprocessing or LPIPS settings across reported and locally measured results. Confirm these before drawing matched-protocol conclusions.",
        "ranking_policy": "Dense ranking across all available methods per metric column; equal displayed values share a rank. PSNR/SSIM descending, LPIPS ascending. Missing data never ranked.",
        "formats": "PSNR 2 decimals, SSIM/LPIPS 3 decimals; source 0.71 and 0.88 are displayed as 0.710 and 0.880, without new precision measurements.",
        "highlight_colors": COLORS,
        "top_three": {col: [{"rank": rank, "value": str(val),
                              "methods": [row["method"] for row in rows if row[col] and Decimal(row[col])==val]}
                             for val, rank in ranks[col].items() if rank <= 3]
                      for col in COLS},
    }
    (HERE / f"{STEM}.provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    print(json.dumps({"output": str(HERE), "rows":len(rows), "metric_columns":len(COLS),
                      "missing_measurements":6, "outputs":["png","pdf","svg","tex","csv","provenance.json"]}, indent=2))


if __name__ == "__main__":
    main()
