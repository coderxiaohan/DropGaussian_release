Historical research archive on exp/mvs-only-dropgaussian

The active branch now retains only MVS initialization and original DropGaussian
densification/pruning. See ../README.md for its current implementation and commands.

The manuscript, figures, tables, recorded experiments, and pipeline tools below
belong to earlier methods, including MVS + EGD + DPP. They are retained unchanged
as historical artifacts, not evidence or runnable full-method instructions for
this MVS-only branch. To rerun EGD/DPP figure exports or pruning replay, use the
saved exp/mvs-vcd-vcp branch at commit e052a19, where those modules still exist.

Archived full-method description follows.

Research document status — 2026-11-19

This directory saves existing drafts and figure revisions. It does not imply
that the historical manuscript has been updated to the current implementation.

Full-method implementation at e052a19
See method_innovations_zh.md for a detailed Chinese explanation of the three
design points, formulas, examples, code mapping and ablation interpretation.
See ../README.md and ../scripts/mvs_complement/ for geometry-complementary
initialization (preserve reconstructed geometry and fill gaps with MVS), followed
by EGD/DPP density control. Internal CLI names remain vcd/vcp; the legacy
trial-pruning implementation and its experiment entrypoints have been removed.
The main Blender entry now uses original DropGaussian random initialization
(10,000 points), without MVS, while retaining EGD/DPP. This initialization
exception needs disclosure in experimental settings; it is not an adaptive gate.
The density controller is adapted from FastGS ideas; renaming does not remove
that provenance. DropGaussian remains the underlying training baseline.

Full-method pipeline illustration
Combined figure: pipeline_figures/geometry_complement_egd_dpp_pipeline_v4.png
Top (a): overall pipeline with expanded geometry-complementary initialization.
Bottom left (b): EGD; bottom right (c): DPP and same-event protection.
The v3 revision adds the non-pruning return path, explicit EGD vote criterion,
and the precise target "Prune unprotected candidates". Base geometry is labeled
precomputed; ordinary Gaussians use a shared neutral color after initialization.
The v4 revision represents protection with one "Same-event protection mask"
box linked directly to the DPP candidate filter. It records the surviving
actual clone parent/child and split-child lineage after native cleanup.
This is a Boolean flag for this event only, not a second Gaussian population,
a transfer/copy operation, a freezing rule or a reliability probability.
The candidate-minus-protected deletion rule and model behavior are unchanged.
Previous combined figure: pipeline_figures/geometry_complement_egd_dpp_pipeline_v3.png
Previous standalone overview: pipeline_figures/geometry_complement_egd_dpp_overview_v4.png
Standalone EGD detail: pipeline_figures/egd_densification_detail_v2.png
Standalone DPP detail: pipeline_figures/dpp_pruning_detail_v2.png
See pipeline_figures/pipeline_split_v2_README.md for captions and interpretation notes.
Corresponding .prompt.txt files record the built-in imagegen prompts and edits.
Earlier combined and overview figures are retained for comparison.
This is a schematic illustration, not an executable event schedule. DPP is a
late event, not an operation executed at every EGD update. For the exact order,
protection scope and Blender protocol exception, use method_innovations_zh.md.

Historical material — not the current method specification
- main.tex, main_zh.tex, main.pdf, main_zh.pdf and main (1).pdf are existing
  CAPA/adaptive-MVS drafts or historical document artifacts. The source drafts
  discuss counterfactual reliability, anchored admission and residual Gaussian
  attributes, which are not implemented by the current complement method.
- TBD entries remain unfilled measurements, not experimental results.
- ../docs/research/mvsdrop_report.md is also an earlier adaptive-method report.
- pipeline_figures/capa_pipeline_v1.png depicts the old method.
- Pipeline v3/v4/v8/v9 are retained intermediate raster revisions.
- v1/v2/v5/v6/v7 have prompt records only, without corresponding saved PNGs here.
- Local .codex/generated_images paths inside historical prompts are editing
  provenance only, not downloadable assets or a promise of exact reproducibility.

No scientific manuscript body was rewritten as part of this save/push operation.
Existing measured results and their limitations are recorded separately in
../docs/results/2026-11-18/README.txt.
