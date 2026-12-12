#!/usr/bin/env python3
"""Typeset the requested four-row Mip-NeRF360 24-view ablation.

Reads its own editable CSV. Black and white only; bold best values among
these four configurations. Does not modify the complete ablation tables.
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

HERE = Path(__file__).resolve().parent
STEM = "ablation_mipnerf36024_progressive"
COLUMNS = ("psnr", "ssim", "lpips", "gaussians_m")
VARIANTS = ("baseline", "complement_only", "complement_egd", "full")
CAPTION = "Ablation on Mip-NeRF360 (24-view). Best results are shown in bold."


def read_data():
    with (HERE / f"{STEM}.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if tuple(row["variant"] for row in rows) != VARIANTS:
        raise ValueError("Expected Baseline, GCI, GCI+EGD, GCI+EGD+DPP in this order")
    for row in rows:
        if None in row:
            raise ValueError("Malformed CSV row")
        for column in COLUMNS:
            if not Decimal(row[column]).is_finite():
                raise ValueError(f"Non-finite {column}: {row['variant']}")
    best = {column: (max if column in ("psnr", "ssim") else min)(
        Decimal(row[column]) for row in rows) for column in COLUMNS}
    return rows, best


def render(rows, best, *, stem=STEM, caption=CAPTION):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    width, height = 1180, 300
    fig = plt.figure(figsize=(width / 100, height / 100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    left, right, start = 25, 1155, 405
    cw = (right - start) / len(COLUMNS)
    body_start, row_height = 78, 38

    def text(x, y, value, size=19, **kwargs):
        kwargs.setdefault("ha", "center")
        ax.text(x, y, value, fontsize=size, va="center", color="black", **kwargs)

    def rule(y, weight):
        ax.plot([left, right], [y, y], color="black", linewidth=weight, solid_capstyle="butt")

    rule(10, 1.8)
    text((left + start) / 2, 42, "Configuration", 20)
    labels = ("PSNR (↑)", "SSIM (↑)", "LPIPS (↓)", r"$N_{\mathrm{GS}}$ (M) ↓")
    for j, label in enumerate(labels):
        text(start + (j + .5) * cw, 42, label, 19)
    rule(72, 1.0)
    for i, row in enumerate(rows):
        y = body_start + (i + .5) * row_height
        text(left + 16, y, row["configuration"], 20, ha="left")
        for j, column in enumerate(COLUMNS):
            text(start + (j + .5) * cw, y, row[column], 20,
                 fontweight="bold" if Decimal(row[column]) == best[column] else "normal")
    rule(body_start + len(rows) * row_height + 7, 1.8)
    text(left, 267, caption, 15, ha="left")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


def export_tex(rows, best, *, stem=STEM, caption=CAPTION):
    lines = [
        f"% Generated from {stem}.csv.",
        "% Requires booktabs and graphicx; no color packages required.",
        "% Source and experiment caveats remain in the companion provenance and README.txt.",
        r"\begin{table}[t]", r"\centering", r"\begingroup",
        r"\setlength{\tabcolsep}{8pt}", r"\renewcommand{\arraystretch}{1.15}",
        r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lcccc}", r"\toprule",
        r"Configuration & PSNR ($\uparrow$) & SSIM ($\uparrow$) & LPIPS ($\downarrow$) & $N_{\mathrm{GS}}$ (M) $\downarrow$ \\",
        r"\midrule",
    ]
    for row in rows:
        cells = [row["configuration"]]
        for column in COLUMNS:
            value = row[column]
            cells.append(r"\textbf{" + value + "}" if Decimal(value) == best[column] else value)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\endgroup",
              r"\caption{" + caption + "}", r"\label{tab:" + stem + "}",
              r"\end{table}"]
    (HERE / f"{stem}.tex").write_text("\n".join(lines) + "\n")


def provenance(rows, best):
    source = HERE / "ablation_metrics.csv"
    with source.open(newline="") as stream:
        raw = {row["variant"]: row for row in csv.DictReader(stream)
               if row["dataset"] == "mipnerf360" and row["n_views"] == "24"}
    checks = {}
    for row in rows:
        original = raw[row["variant"]]
        expected = {metric: f"{Decimal(original[metric]):.{2 if metric == 'psnr' else 3}f}"
                    for metric in ("psnr", "ssim", "lpips")}
        expected["gaussians_m"] = f"{Decimal(original['gaussians']) / Decimal(1000000):.3f}"
        checks[row["variant"]] = {"source_directory": original["source"],
                                   "matches_local_rounded_values": all(row[c] == expected[c] for c in COLUMNS)}
    metadata = {
        "dataset": "Mip-NeRF360", "n_views": 24,
        "source": "The four configurations and displayed values explicitly requested by the user, derived from the local ablation snapshot.",
        "csv_sha256": hashlib.sha256((HERE / f"{STEM}.csv").read_bytes()).hexdigest(),
        "local_ablation_csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "gaussian_unit": "Millions of final Gaussians, averaged across scenes; not the initialization count.",
        "ranking": "Best only, among the four displayed rows. Maximize PSNR/SSIM, minimize LPIPS/final Gaussian count. Ties are all bold.",
        "best": {c: {"value": str(best[c]), "variants": [r["variant"] for r in rows if Decimal(r[c]) == best[c]]}
                 for c in COLUMNS},
        "local_snapshot_checks": checks,
        "style": "Black and white; bold metric winners only; no cell shading.",
        "interpretation": "Progressive ablation, not a replacement for all eight module combinations. Observed differences do not isolate pruning causality: pre-pruning trajectories differ between the existing independent runs. See ablation_sources.json for recorded protocol and dirty-worktree limitations.",
    }
    (HERE / f"{STEM}.provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    rows, best = read_data()
    render(rows, best)
    export_tex(rows, best)
    provenance(rows, best)
    print(json.dumps({"directory": str(HERE), "stem": STEM, "rows": len(rows),
                      "bold_metric_cells": sum(Decimal(r[c]) == best[c] for r in rows for c in COLUMNS),
                      "formats": ["png", "pdf", "svg", "tex", "csv", "provenance.json"]}, indent=2))


if __name__ == "__main__":
    main()
