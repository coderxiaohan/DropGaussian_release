"""GDR (gradient-guided directional refinement) split geometry.

The geometry is adapted from ImprovedGS LAS; the project module name changes,
while the split operator and DropGaussian candidate selection stay unchanged.

Copyright (c) 2026 ImprovedGS authors and Zhejiang University.
See LICENSE_IMPROVEDGS.md for the upstream non-commercial research license.
Modified adaptation: extract the fixed-default split geometry into a device-agnostic
helper, without ImprovedGS importance sampling, budgets, or other density policies.
Source: XiaoBin2001/Improved-GS, scene/gaussian_model_densification.py,
commit 20b5db343a87c2f9fb4b70c6e39ff1f042a8a47a, long_axis_split.
"""

import math

import torch


GDR_SPLIT_DISTANCE = 0.45
GDR_OPACITY_REDUCTION = 0.6
GDR_REFERENCE_COMMIT = "20b5db343a87c2f9fb4b70c6e39ff1f042a8a47a"


def gdr_split_geometry(xyz, scales, rotation_matrices):
    """Return two children per parent using activated scales and local-to-world R.

    Inputs have shapes (N, 3), (N, 3), and (N, 3, 3). Outputs have shape
    (2N, 3), with all positive-axis children followed by all negative-axis
    children. Ties choose the first longest axis, matching upstream torch.max.
    The offset uses the parent's 3-sigma support, not one standard deviation.
    """
    max_values, max_indices = torch.max(scales, dim=1, keepdim=True)
    axis_mask = torch.zeros_like(scales, dtype=torch.bool).scatter(1, max_indices, True)
    offsets = scales * axis_mask * 3.0 * GDR_SPLIT_DISTANCE
    offsets = torch.cat((offsets, -offsets), dim=0)
    child_xyz = torch.bmm(rotation_matrices.repeat(2, 1, 1), offsets.unsqueeze(-1)).squeeze(-1)
    child_xyz = child_xyz + xyz.repeat(2, 1)

    rate_w = 1.0 - GDR_SPLIT_DISTANCE
    rate_h = math.sqrt(1.0 - GDR_SPLIT_DISTANCE ** 2)
    child_scales = scales.scatter(1, max_indices, max_values * rate_w / rate_h).repeat(2, 1) * rate_h
    return child_xyz, child_scales
