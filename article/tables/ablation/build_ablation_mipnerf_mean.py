#!/usr/bin/env python3
"""Typeset the editable 12/24-view mean CSV without overwriting measurements.

Default: read the existing mean CSV and regenerate figures/LaTeX/provenance.
Only --recompute-local explicitly replaces that CSV with local setting means.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from decimal import Decimal

from build_ablation_progressive import HERE, COLUMNS, VARIANTS, render, export_tex

STEM = "ablation_mipnerf360_mean_progressive"
CAPTION = "Ablation on Mip-NeRF360 (mean of 12- and 24-view). Best results are shown in bold."
SOURCE = HERE / "ablation_metrics.csv"
LABELS = ("Baseline", "GCI", "GCI + EGD", "GCI + EGD + DPP")


def read_existing_rows():
    """The user-edited aggregate is authoritative; do not read local results."""
    csv_path = HERE / f"{STEM}.csv"
    with csv_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["variant", "configuration", *COLUMNS]:
            raise ValueError("Unexpected mean CSV columns")
        rows = list(reader)
    if tuple(row["variant"] for row in rows) != VARIANTS:
        raise ValueError("Expected Baseline, GCI, GCI+EGD, GCI+EGD+DPP in this order")
    for row in rows:
        if None in row or not row["configuration"]:
            raise ValueError("Malformed mean CSV row")
        for metric in COLUMNS:
            if not Decimal(row[metric]).is_finite():
                raise ValueError(f"Non-finite {metric} for {row['variant']}")
    best = {m: (max if m in ("psnr", "ssim") else min)(Decimal(row[m]) for row in rows)
            for m in COLUMNS}
    return rows, best


def average_rows():
    with SOURCE.open(newline="") as stream:
        selected = [row for row in csv.DictReader(stream)
                    if row["dataset"] == "mipnerf360" and row["n_views"] in ("12", "24")
                    and row["variant"] in VARIANTS]
    index = {(row["variant"], row["n_views"]): row for row in selected}
    expected = {(variant, views) for variant in VARIANTS for views in ("12", "24")}
    if len(selected) != len(expected) or set(index) != expected:
        raise ValueError("Each of the four configurations needs exactly one 12-view and one 24-view row")
    rows, records = [], []
    for variant, label in zip(VARIANTS, LABELS):
        sources = [index[(variant, views)] for views in ("12", "24")]
        for source in sources:
            if source["scene_count"] != "7" or source["iteration"] != "10000":
                raise ValueError("Expected seven scenes per setting, evaluated at iteration 10000")
        means = {}
        for metric in ("psnr", "ssim", "lpips", "gaussians"):
            values = [Decimal(source[metric]) for source in sources]
            if not all(value.is_finite() for value in values):
                raise ValueError(f"Non-finite {metric} for {variant}")
            means[metric] = sum(values) / Decimal(2)
        row = {"variant": variant, "configuration": label,
               **{m: f"{means[m]:.{2 if m == 'psnr' else 3}f}" for m in ("psnr", "ssim", "lpips")},
               "gaussians_m": f"{means['gaussians'] / Decimal(1000000):.3f}"}
        rows.append(row)
        records.append({"variant": variant, "sources": sources,
                        "unrounded_mean": {k: str(v) for k, v in means.items()}})
    best = {m: (max if m in ("psnr", "ssim") else min)(Decimal(row[m]) for row in rows)
            for m in COLUMNS}
    return rows, best, records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-local", action="store_true",
                        help="Explicitly OVERWRITE the mean CSV using ablation_metrics.csv; do not use to render remote rerun results.")
    parser.add_argument("--source-note", help="Source description for user-supplied CSV results; saved in provenance, not the caption.")
    args = parser.parse_args(argv)
    if args.recompute_local and args.source_note:
        parser.error("--source-note describes an existing user CSV; do not combine it with --recompute-local")
    csv_path = HERE / f"{STEM}.csv"
    metadata_path = HERE / f"{STEM}.provenance.json"
    if args.recompute_local:
        rows, best, records = average_rows()
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("variant", "configuration", *COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
        source_metadata = {
            "source_type": "computed_from_local_settings",
            "source": str(SOURCE.relative_to(HERE)),
            "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "aggregation": "Arithmetic mean of the unrounded 12-view and 24-view setting-level means. Each setting contains the same seven scenes. PSNR is averaged in dB, not recomputed from pooled MSE.",
            "aggregation_verified_from_per_setting_results": True,
            "records": records,
            "interpretation": "A cross-view-setting summary of a progressive ablation. Averaging does not establish gains in each individual setting or isolate pruning causality; existing local runs differ before the pruning event.",
        }
    else:
        if not csv_path.exists():
            parser.error("Mean CSV not found; provide it, or explicitly use --recompute-local")
        rows, best = read_existing_rows()
        previous = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        old_note = previous.get("source_note") if previous.get("source_type") == "user_supplied_csv" else None
        source_metadata = {
            "source_type": "user_supplied_csv",
            "source": csv_path.name,
            "source_note": args.source_note or old_note or "User-provided aggregate CSV; no recomputation from local setting results.",
            "aggregation": "Values supplied as the mean of the 12-view and 24-view settings. Per-setting remote results were not provided for independent recomputation.",
            "aggregation_verified_from_per_setting_results": False,
            "remote_logs_independently_verified": False,
            "interpretation": "This export verifies transcription and ranking only, not execution, matched protocols, per-setting aggregation, or causal module gains. Existing local per-setting/factorial tables are separate and unchanged.",
        }
    csv_digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    render(rows, best, stem=STEM, caption=CAPTION)
    export_tex(rows, best, stem=STEM, caption=CAPTION)
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != csv_digest:
        raise RuntimeError("Mean CSV changed during rendering; rerun from a stable input")
    metadata = {
        "dataset": "Mip-NeRF360", "view_settings": [12, 24], "view_weights": [0.5, 0.5],
        **source_metadata,
        "csv_sha256": csv_digest,
        "gaussian_unit": "Millions of final Gaussians, reported as the mean over the two view settings; not a sum or initialization count.",
        "display": "Preserve the numeric strings in the mean CSV. Black-and-white, best displayed value only; ties are all bold.",
        "best": {m: {"value": str(best[m]), "variants": [r["variant"] for r in rows if Decimal(r[m]) == best[m]]}
                 for m in COLUMNS},
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"stem": STEM, "rows": rows, "output": str(HERE)}, indent=2))


if __name__ == "__main__":
    main()
