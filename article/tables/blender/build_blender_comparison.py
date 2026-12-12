#!/usr/bin/env python3
"""Render the supplied Blender results without modifying any measurements.

NeRF rows use the user's stated reproductions on another server; Gaussian rows
use the user's experimental results. Remote logs are not independently checked
by this renderer. Sources are recorded in the CSV and provenance record.
"""
from __future__ import annotations

import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
STEM = "blender_comparison"
COLS = ("psnr", "ssim", "lpips")
COLORS = {1: "#FFC2C2", 2: "#FFDFC0", 3: "#FFFFB8"}


def read_data():
    with (HERE / f"{STEM}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10
    assert [row["family"] for row in rows] == ["NeRF-based"]*5 + ["3DGS-based"]*5
    assert all(None not in row and all(row[c] for c in COLS) for row in rows)
    # The provenance record must agree with the sources declared in the CSV.
    expected_sources = {"NeRF-based": "User-reported reproduction on another server",
                        "3DGS-based": "User experiment screenshot"}
    if any(row["source"] != expected_sources[row["family"]] for row in rows):
        raise ValueError("CSV sources differ from the provenance record; update provenance before rendering.")
    ranks = {}
    for col in COLS:
        values = sorted({Decimal(row[col]) for row in rows}, reverse=col != "lpips")
        ranks[col] = {value: i+1 for i, value in enumerate(values)}
    return rows, ranks


def rank_of(row, col, ranks):
    return ranks[col][Decimal(row[col])]


def render(rows, ranks):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(8.4, 5.0), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 840)
    ax.set_ylim(500, 0)
    ax.axis("off")
    left, right, start = 20, 820, 330
    cw = (right-start)/3
    centers = [96+i*31 for i in range(5)] + [267+i*31 for i in range(5)]

    def text(x, y, value, size=17, **kwargs):
        kwargs.setdefault("ha", "center")
        return ax.text(x, y, value, fontsize=size, va="center", **kwargs)

    def hline(y, weight):
        ax.plot([left, right], [y, y], color="black", linewidth=weight, solid_capstyle="butt")

    hline(10, 1.8)
    text(184, 40, "Methods", 19)
    for j, label in enumerate(("PSNR (↑)", "SSIM (↑)", "LPIPS (↓)")):
        text(start+(j+.5)*cw, 40, label, 18)
    hline(69, 1.1)
    for row, y in zip(rows, centers):
        text(95, y, row["method"], 18, ha="left")
        for j, col in enumerate(COLS):
            rank = rank_of(row, col, ranks)
            if rank in COLORS:
                ax.add_patch(Rectangle((start+j*cw, y-15.5), cw, 31,
                                       facecolor=COLORS[rank], edgecolor="none"))
            text(start+(j+.5)*cw, y, row[col], 18)
    text(48, (centers[0]+centers[4])/2, "NeRF-based", 18, rotation=90)
    text(48, (centers[5]+centers[9])/2, "3DGS-based", 18, rotation=90)
    hline(242, 1.1)
    hline(414, 1.8)
    for ya, yb in ((80.5, 235.5), (251.5, 406.5)):
        ax.plot([start, start], [ya, yb], color="black", linewidth=.65)
    caption = [
        "Table 3. Sparse-view synthesis on Blender. Red, orange, and yellow",
        "mark the best, second-best, and third-best results, respectively.",
    ]
    for i, line in enumerate(caption):
        text(20, 440+i*25, line, 14, ha="left")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"{STEM}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def latex(rows, ranks):
    lines = [
        "% Generated from the current blender_comparison.csv without changing its numeric values.",
        "% NeRF reproduction results are author-provided; remote logs were not independently verified here.",
        "% Requires booktabs, multirow, graphicx, xcolor, colortbl.",
        "% Add \\usepackage{colortbl} and \\usepackage{multirow} if not already loaded.",
        r"\begin{table}[t]", r"\centering", r"\begingroup",
        r"\definecolor{blenderbest}{HTML}{FFC2C2}",
        r"\definecolor{blendersecond}{HTML}{FFDFC0}",
        r"\definecolor{blenderthird}{HTML}{FFFFB8}",
        r"\setlength{\tabcolsep}{6pt}", r"\renewcommand{\arraystretch}{1.08}",
        r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{cl|ccc}", r"\toprule",
        r"\multicolumn{2}{c}{Methods} & PSNR ($\uparrow$) & SSIM ($\uparrow$) & LPIPS ($\downarrow$) \\",
        r"\midrule",
    ]
    names = {1: "blenderbest", 2: "blendersecond", 3: "blenderthird"}
    for i, row in enumerate(rows):
        if i == 5:
            lines.append(r"\midrule")
        family = (r"\multirow{5}{*}{\rotatebox{90}{"+row["family"]+"}}") if i in (0, 5) else ""
        cells = [family, row["method"]]
        for col in COLS:
            rank = rank_of(row, col, ranks)
            prefix = r"\cellcolor{"+names[rank]+"}" if rank in names else ""
            cells.append(prefix+row[col])
        lines.append(" & ".join(cells)+r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}%", "}", r"\endgroup",
        r"\caption{Sparse-view synthesis on Blender. Red, orange, and yellow mark the best, second-best, and third-best results, respectively.}",
        r"\label{tab:blender_comparison}", r"\end{table}",
    ])
    (HERE / f"{STEM}.tex").write_text("\n".join(lines)+"\n")


def main():
    rows, ranks = read_data()
    render(rows, ranks)
    latex(rows, ranks)
    metadata = {
        "source": "Current user-edited blender_comparison.csv. The user states that its NeRF values are real reproduction results obtained on another server; Gaussian values are from the user's earlier experimental screenshot.",
        "nerf_policy": "Use the current user-provided values without numeric changes. These are attributed to user-reported reproductions, not to the DropGaussian paper.",
        "gaussian_policy": "All five Gaussian rows use the user's supplied measurements; the paper's Gaussian rows and original Ours are not retained.",
        "csv_sha256": hashlib.sha256((HERE / f"{STEM}.csv").read_bytes()).hexdigest(),
        "row_sources": {row["method"]: row["source"] for row in rows},
        "remote_logs_independently_verified": False,
        "ranking_policy": "Top three distinct values across all displayed methods. Decimal comparisons; PSNR/SSIM descending, LPIPS ascending; ties same color.",
        "reference_numbers": "Omitted because numbering in the source paper is not the current manuscript's numbering.",
        "protocol_note": "Remote experiment logs and configurations were not provided here. This typesetting task verifies transcription and ranking, not experiment execution or matching train/test splits, preprocessing, image resolution and LPIPS settings across methods.",
        "highlight_colors": COLORS,
        "top_three": {col: [{"rank":rank, "value":str(value),
                              "methods":[row["method"] for row in rows if Decimal(row[col])==value]}
                             for value, rank in ranks[col].items() if rank <= 3]
                      for col in COLS},
        "reproduce": "python article/tables/blender/build_blender_comparison.py",
    }
    (HERE / f"{STEM}.provenance.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(json.dumps({"directory":str(HERE), "methods":len(rows), "measurements":len(rows)*len(COLS),
                      "formats":["png","pdf","svg","tex","csv","provenance.json"]}, indent=2))


if __name__ == "__main__":
    main()
