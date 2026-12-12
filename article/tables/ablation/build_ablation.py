#!/usr/bin/env python3
"""Export module ablations from an editable CSV; never launch training.

Use --collect only to refresh the CSV from the explicitly mapped local runs.
The default invocation renders the CSV without overwriting its measurements.
"""
from __future__ import annotations

import argparse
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
REPO = HERE.parents[2]
CSV_PATH = HERE / "ablation_metrics.csv"
SOURCE_PATH = HERE / "ablation_sources.json"
COLORS = {1: "#FFC2C2", 2: "#FFDFC0", 3: "#FFFFB8"}
METRICS = ("psnr", "ssim", "lpips")
VARIANTS = {
    "baseline": ("Baseline", 0, 0, 0),
    "complement_only": ("GCI", 1, 0, 0),
    "egd_only": ("EGD", 0, 1, 0),
    "dpp_only": ("DPP", 0, 0, 1),
    "complement_egd": ("GCI + EGD", 1, 1, 0),
    "complement_dpp": ("GCI + DPP", 1, 0, 1),
    "egd_dpp": ("EGD + DPP", 0, 1, 1),
    "full": ("Full method", 1, 1, 1),
}
BLENDER_VARIANTS = ("baseline", "egd_only", "dpp_only", "egd_dpp")
DATASETS = {
    "llff": ("LLFF", (3, 6, 9),
             "fern flower fortress horns leaves orchids room trex".split()),
    "dtu": ("DTU", (3, 6, 9),
            "scan8 scan21 scan30 scan31 scan34 scan38 scan40 scan41 scan45 scan55 scan63 scan82 scan103 scan110 scan114".split()),
    "mipnerf360": ("Mip-NeRF360", (12, 24),
                   "bicycle bonsai counter garden kitchen room stump".split()),
    "blender": ("Blender", (8,),
                "chair drums ficus hotdog lego materials mic ship".split()),
}
FIELDS = ["dataset", "n_views", "variant", "gci", "egd", "dpp",
          *METRICS, "gaussians", "training_time_s", "scene_count",
          "iteration", "source", "status"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def variants_for(dataset):
    return BLENDER_VARIANTS if dataset == "blender" else tuple(VARIANTS)


def source_dir(dataset, views, variant):
    if variant == "full":
        return REPO / "output/mvs_complement_egd_fastgs/coverage/keep_base" / f"{dataset}{views}"
    return REPO / "output/ablation" / variant / f"{dataset}{views}"


def verify_method(manifest, variant, dataset, views):
    """Check executed behavior, not historical directory/flag names alone."""
    _, gci, egd, dpp = VARIANTS[variant]
    assert manifest["status"] == "completed", "incomplete training"
    assert manifest["completed_iterations"] == 10000, "not iteration 10000"
    assert manifest["n_views"] == views, "view-count mismatch"
    assert manifest["metricboost_mode"] == "dropgaussian", "not DropGaussian regularization"
    dc = manifest.get("density_control") or {}
    mode = dc.get("config", {}).get("mode", "none")
    assert mode == ("vcd" if egd else "none"), f"unexpected densification gate: {mode}"
    pruning = manifest.get("fastgs_pruning") or {}
    if dpp:
        config = pruning.get("config", {})
        assert config.get("strategy") == "fastgs", "not the DPP pruning backend"
        assert config.get("protect_egd") is True, "same-event protection disabled"
        assert pruning.get("events"), "no executed DPP events"
        assert all(e.get("egd_protection_enabled") is True for e in pruning["events"]), "unprotected pruning event"
        if not egd:
            assert config.get("dpp_only") is True, "expected native ADC with DPP"
    else:
        assert not pruning.get("events"), "unexpected DPP events"
        assert not any(e.get("vcp_verified", 0) or e.get("vcp_trial_count", 0)
                       for e in dc.get("events", [])), "legacy TBP events cannot be used here"
    init = manifest["initialization_source"]
    if dataset == "blender":
        assert manifest["protocol"]["rand_pcd"] is True, "expected random initialization"
        assert manifest["initial_point_count"] == 10000, "unexpected random point budget"
        assert manifest["init_mode"] != "mvs_anywhere", "MVS is not active in this Blender ablation"
    elif gci:
        assert init.get("fusion_policy") == "baseline_geometry_mvs_complement", "not complementary initialization"
        assert init.get("selection") == "base_plus_coverage_mvs", "not coverage sampling"
        assert init.get("complement_initialization", {}).get("base_is_geometry") is True, "no valid base geometry"
    else:
        assert manifest["init_mode"] != "mvs_anywhere", "unexpected MVS initialization"


def collect():
    rows, records, protocol_by_scene = [], [], {}
    for dataset, (_, view_list, expected_scenes) in DATASETS.items():
        for views in view_list:
            for variant in variants_for(dataset):
                folder = source_dir(dataset, views, variant)
                _, gci, egd, dpp = VARIANTS[variant]
                row = {key: "" for key in FIELDS}
                row.update(dataset=dataset, n_views=views, variant=variant,
                           gci=gci, egd=egd, dpp=dpp,
                           source=str(folder.relative_to(REPO)))
                record = {"dataset": dataset, "n_views": views, "variant": variant,
                          "source": row["source"]}
                per_scene = folder / "metrics_per_scene.csv"
                summary_path = folder / "metrics_summary.json"
                if not per_scene.exists() or not summary_path.exists():
                    row["status"] = "missing"
                    record["status"] = "missing"
                    rows.append(row)
                    records.append(record)
                    continue
                with per_scene.open(newline="") as stream:
                    scenes = list(csv.DictReader(stream))
                summary = json.loads(summary_path.read_text())
                assert len(scenes) == len(expected_scenes), f"{folder}: incomplete scene set"
                assert sorted(r["scene"] for r in scenes) == sorted(expected_scenes), f"{folder}: unexpected scenes"
                assert summary["scene_count"] == len(scenes), f"{folder}: incorrect summary count"
                assert summary["iteration"] == 10000, f"{folder}: wrong summary iteration"
                record["manifests"] = []
                for scene in scenes:
                    manifest_path = folder / scene["scene"] / "manifest.json"
                    manifest = json.loads(manifest_path.read_text())
                    try:
                        verify_method(manifest, variant, dataset, views)
                    except AssertionError as exc:
                        raise ValueError(f"{manifest_path}: {exc}") from exc
                    assert int(scene["n_views"]) == views and int(scene["iterations"]) == 10000
                    record["manifests"].append({"scene": scene["scene"], "sha256": sha(manifest_path),
                                                 "git_commit": manifest.get("git_commit"),
                                                 "git_dirty": manifest.get("git_dirty")})
                    protocol = manifest["protocol"]
                    key = (dataset, views, scene["scene"])
                    protocol_by_scene.setdefault(key, []).append((variant, protocol))
                for column, source_column in [(m, m) for m in METRICS] + [("gaussians", "gaussians"), ("training_time_s", "training_time")]:
                    value = sum(Decimal(s[source_column]) for s in scenes) / len(scenes)
                    assert abs(value - Decimal(str(summary[source_column]))) < Decimal("0.000001"), f"{folder}: summary mismatch {column}"
                    row[column] = str(value)
                row.update(scene_count=len(scenes), iteration=10000, status="local_result")
                record.update(status="local_result", scene_count=len(scenes),
                              per_scene_sha256=sha(per_scene), summary_sha256=sha(summary_path))
                rows.append(row)
                records.append(record)
    # Compare recorded protocol fields; missing evidence is not called a match.
    differences = []
    compare_fields = ("dataset_name", "iterations", "n_views", "resolution", "seed",
                      "source_path", "train_camera_names", "test_camera_names",
                      "white_background", "rand_pcd", "base_initialization_sha256")
    for key, protocols in protocol_by_scene.items():
        reference = next((p for v, p in protocols if v == "baseline"), None)
        if reference is None:
            differences.append({"setting": list(key), "reason": "baseline manifest unavailable"})
            continue
        for variant, protocol in protocols:
            for field in compare_fields:
                if field not in reference or field not in protocol:
                    differences.append({"setting": list(key), "variant": variant,
                                        "field": field, "reason": "not recorded in both manifests"})
                elif reference[field] != protocol[field]:
                    differences.append({"setting": list(key), "variant": variant, "field": field,
                                        "baseline": reference[field], "value": protocol[field]})
    with CSV_PATH.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "source_policy": "Local completed runs only; no copied comparison-table screenshots, no inferred results, no legacy TBP relabeling.",
        "aggregation": "Arithmetic mean of all configured scenes for each dataset/view setting, recomputed from metrics_per_scene.csv and checked against metrics_summary.json.",
        "module_semantics": {"GCI": "coverage-based geometry-complementary initialization",
                             "EGD": "multiview error-support gate for densification, not all shared support computation",
                             "DPP": "pruning with same-event densification protection; original density cleanup is retained"},
        "blender": "GCI is inactive; only the four unique density-control configurations are shown, using their own ablation runs. EGD+DPP is the full active configuration on Blender.",
        "fairness_limits": "Manifest checks cannot prove identical code in dirty worktrees, execution environments, or every evaluation option. Recorded timing is not a controlled speed benchmark. A comparison with/without GCI is not an equal-initial-point-count experiment.",
        "csv_sha256_at_collection": sha(CSV_PATH),
        "protocol_differences_or_missing_evidence": differences,
        "records": records,
    }
    SOURCE_PATH.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Collected {len(rows)} rows; protocol differences/missing fields: {len(differences)}")


def load_rows():
    with CSV_PATH.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {}
    for row in rows:
        key = (row["dataset"], int(row["n_views"]), row["variant"])
        assert key not in indexed, f"duplicate measurement: {key}"
        assert row["variant"] in variants_for(row["dataset"])
        assert int(row["n_views"]) in DATASETS[row["dataset"]][1]
        assert tuple(int(row[m]) for m in ("gci", "egd", "dpp")) == VARIANTS[row["variant"]][1:]
        for metric in METRICS:
            if row[metric]:
                value = Decimal(row[metric])
                assert value.is_finite(), f"non-finite value: {key}, {metric}"
        indexed[key] = row
    expected = {(d, v, name) for d, (_, views, _) in DATASETS.items()
                for v in views for name in variants_for(d)}
    assert set(indexed) == expected, "CSV must contain each experiment once (blank metrics are permitted)"
    return indexed


def formatted(value, metric):
    return f"{Decimal(value):.{2 if metric == 'psnr' else 3}f}" if value else "—"


def table_spec():
    yield "ablation_comparison", [("llff", 3, "LLFF · 3-view"), ("dtu", 3, "DTU · 3-view"),
                                   ("mipnerf360", 12, "Mip-NeRF360 · 12-view")], tuple(VARIANTS), "LLFF, DTU, and Mip-NeRF360", False
    for dataset, (title, views, _) in DATASETS.items():
        yield f"ablation_{dataset}", [(dataset, v, f"{v}-view") for v in views], variants_for(dataset), title, dataset == "blender"


def render_table(stem, groups, variants, dataset_title, blender, rows):
    modules = ("EGD", "DPP") if blender else ("GCI", "EGD", "DPP")
    columns = [(d, v, metric) for d, v, _ in groups for metric in METRICS]
    cells = [[formatted(rows[(d, v, variant)][metric], metric) for d, v, metric in columns]
             for variant in variants]
    ranks = []
    for j, (_, _, metric) in enumerate(columns):
        values = sorted({Decimal(c[j]) for c in cells if c[j] != "—"}, reverse=metric != "lpips")
        ranks.append({v: i + 1 for i, v in enumerate(values)})
    names = [VARIANTS[v][0] for v in variants]
    # Same serif, three-line layout and colors as the comparison tables.
    metric_width = 115
    start = 255 + 60 * len(modules)
    width = start + metric_width * len(columns) + 25
    body_start, row_height = 115, 33
    bottom = body_start + row_height * len(variants) + 8
    height = bottom + 86
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(width / 100, height / 100), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def text(x, y, value, size=16, **kwargs):
        kwargs.setdefault("ha", "center")
        ax.text(x, y, value, fontsize=size, va="center", **kwargs)

    def line(y, weight=1, x1=25, x2=None):
        ax.plot([x1, width - 25 if x2 is None else x2], [y, y],
                color="black", linewidth=weight, solid_capstyle="butt")

    line(10, 1.8)
    text(130, 60, "Variant", 18)
    for i, module in enumerate(modules):
        text(255 + i * 60 + 30, 60, module, 16)
    for k, (_, _, title) in enumerate(groups):
        x = start + k * 3 * metric_width
        text(x + 1.5 * metric_width, 34, title, 17)
        line(57, .65, x + 10, x + 3 * metric_width - 10)
        for j, label in enumerate(("PSNR (↑)", "SSIM (↑)", "LPIPS (↓)")):
            text(x + (j + .5) * metric_width, 81, label, 16)
    line(105, 1.1)
    for i, (variant, values) in enumerate(zip(variants, cells)):
        y = body_start + row_height * (i + .5)
        text(36, y, names[i], 17, ha="left", fontweight="bold" if variant == "full" else "normal")
        switches = dict(zip(("GCI", "EGD", "DPP"), VARIANTS[variant][1:]))
        for j, module in enumerate(modules):
            x = 255 + j * 60 + 30
            if switches[module]:
                # Vector tick: avoids missing-glyph substitution in serif fonts.
                ax.plot([x - 6, x - 1, x + 8], [y, y + 5, y - 7], color="black", linewidth=1.3)
            else:
                text(x, y, "—", 15, color="#777777")
        for j, value in enumerate(values):
            rank = ranks[j].get(Decimal(value)) if value != "—" else None
            if rank in COLORS:
                ax.add_patch(Rectangle((start + j * metric_width, y - row_height / 2),
                                       metric_width, row_height, facecolor=COLORS[rank], edgecolor="none"))
            text(start + (j + .5) * metric_width, y, value, 17)
        if not blender and i in (0, 3, 6):
            line(y + row_height / 2, .55)
    for j in range(len(groups)):
        x = start + j * 3 * metric_width
        ax.plot([x, x], [body_start, bottom - 8], color="black", linewidth=.6)
    line(bottom, 1.8)
    caption = f"Module ablation on {dataset_title}."
    text(25, bottom + 26, caption, 13, ha="left")
    text(25, bottom + 52, "Red, orange, and yellow mark the best, second-best, and third-best results, respectively.",
         13 if width > 1000 else 11, ha="left")
    for ext in ("png", "pdf", "svg"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=240, facecolor="white")
    plt.close(fig)
    export_tex(stem, groups, variants, modules, cells, ranks, caption)
    return {"groups": groups, "variants": variants,
            "top_three": [{"dataset": d, "n_views": v, "metric": m,
                           "ranking": [{"rank": rank, "displayed_value": str(value),
                                        "variants": [variant for variant, row in zip(variants, cells)
                                                     if row[j] != "—" and Decimal(row[j]) == value]}
                                       for value, rank in ranks[j].items() if rank <= 3]}
                          for j, (d, v, m) in enumerate(columns)]}


def export_tex(stem, groups, variants, modules, cells, ranks, caption):
    fixed = 1 + len(modules)
    lines = ["% Generated from ablation_metrics.csv; sources and semantics in README.md and ablation_sources.json.",
             "% Requires booktabs, multirow, graphicx, amssymb, xcolor, colortbl.",
             r"\begin{table*}[t]", r"\centering", r"\begingroup",
             r"\definecolor{ablbest}{HTML}{FFC2C2}", r"\definecolor{ablsecond}{HTML}{FFDFC0}",
             r"\definecolor{ablthird}{HTML}{FFFFB8}", r"\setlength{\tabcolsep}{5pt}",
             r"\renewcommand{\arraystretch}{1.1}", r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{l" + "c" * len(modules) + "|ccc" * len(groups) + "}", r"\toprule"]
    lines.append(" & ".join([r"\multirow{2}{*}{" + name + "}" for name in ("Variant", *modules)] +
                            [r"\multicolumn{3}{c}{" + title.replace(" · ", " / ") + "}" for _, _, title in groups]) + r" \\")
    lines.append("".join(r"\cmidrule(lr){" + f"{fixed+1+3*k}-{fixed+3+3*k}" + "}" for k in range(len(groups))))
    lines.append(" & ".join([""] * fixed + [r"PSNR ($\uparrow$)", r"SSIM ($\uparrow$)", r"LPIPS ($\downarrow$)"] * len(groups)) + r" \\")
    lines.append(r"\midrule")
    color_names = {1: "ablbest", 2: "ablsecond", 3: "ablthird"}
    for i, variant in enumerate(variants):
        name, gci, egd, dpp = VARIANTS[variant]
        switches = dict(zip(("GCI", "EGD", "DPP"), (gci, egd, dpp)))
        row = [r"\textbf{" + name + "}" if variant == "full" else name]
        row += [r"$\checkmark$" if switches[m] else "---" for m in modules]
        for j, value in enumerate(cells[i]):
            rank = ranks[j].get(Decimal(value)) if value != "—" else None
            prefix = r"\cellcolor{" + color_names[rank] + "}" if rank in color_names else ""
            row.append(prefix + ("---" if value == "—" else value))
        lines.append(" & ".join(row) + r" \\")
        if len(variants) == 8 and i in (0, 3, 6):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\endgroup",
              r"\caption{" + caption + " Red, orange, and yellow mark the best, second-best, and third-best results, respectively.}",
              r"\label{tab:" + stem + "}", r"\end{table*}"]
    (HERE / f"{stem}.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Explicitly refresh ablation_metrics.csv from mapped local outputs before rendering.")
    args = parser.parse_args()
    if args.collect:
        collect()
    elif not CSV_PATH.exists():
        parser.error("CSV not found; run once with --collect")
    rows = load_rows()
    metadata = {"csv_sha256": sha(CSV_PATH),
                "ranking": "Dense ranking per displayed metric column; ties share colors; missing measurements are excluded.",
                "csv_matches_collection_snapshot": SOURCE_PATH.exists() and json.loads(SOURCE_PATH.read_text()).get("csv_sha256_at_collection") == sha(CSV_PATH),
                "tables": {}}
    for spec in table_spec():
        metadata["tables"][spec[0]] = render_table(*spec, rows)
    (HERE / "ablation_render.provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"output": str(HERE), "rows": len(rows), "tables": list(metadata["tables"]),
                      "formats": ["png", "pdf", "svg", "tex"]}, indent=2))


if __name__ == "__main__":
    main()
