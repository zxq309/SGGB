# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
CDG — Cross-head Deconfliction of Gradients (research add-on).

Motivation
----------
In the NMS-free dual-head paradigm (YOLOv10 / YOLO26), the inference-time
one-to-one (o2o) branch is trained with a ``stop-gradient`` so that it cannot
shape the shared backbone/neck features. SGGB (see ``head.py``) removes that
barrier: it lets a fraction ``lambda`` of the o2o gradient flow back into the
shared features. But the moment both heads write to the shared features, a NEW
problem appears — the dense one-to-many (o2m) gradient and the sparse o2o
gradient can point in *conflicting* directions on the shared representation,
and this conflict is worst for tiny / low-SNR objects (o2m assigns many
positives, o2o assigns one, so their update directions diverge most there).

CDG resolves that conflict at the point where the two branch gradients meet the
shared features, using a per-location projection in the spirit of PCGrad
(Yu et al., 2020, "Gradient Surgery for Multi-Task Learning"). The delta versus
off-the-shelf gradient surgery is NOT the projection math (that is standard) —
it is (1) the *pair* being deconflicted (the two assignment heads o2m/o2o,
which no prior work deconflicts) and (2) the *causal coupling to SGGB*
(the conflict only exists because SGGB opened the gate, so CDG is the mechanism
that makes SGGB safe/effective).

Design properties
-----------------
* Implemented as a ``torch.autograd.Function`` placed exactly at the o2m/o2o
  fork on the shared features. Its ``backward`` receives the two branch
  gradients *separately* (they are the grads of its two output views), so no
  fragile double-backward / manual ``.grad`` surgery is needed. It composes
  cleanly with AMP, DDP and gradient accumulation.
* ``CDG_BETA = 0.0`` (default) bypasses the Function entirely → bit-identical
  baseline. ``beta`` is a smooth knob: ``0`` = plain gradient sum (baseline),
  ``1`` = full PCGrad-style deconfliction, in-between = interpolation.
* Forward values are the identity (both output views equal the input), so the
  network's forward pass and inference are never affected.
* CDG is a NO-OP unless SGGB is active (``lambda > 0``): if o2o is fully
  detached, its gradient to the shared features is zero, there is no conflict,
  and CDG returns exactly the baseline sum. This encodes the intended
  dependency CDG(beta) needs SGGB(lambda) > 0 to do anything.

IMPORTANT (validate on hardware): the projection is verified numerically on CPU
in ``tests/test_cdg_math.py``, but the end-to-end training interaction should be
sanity-checked once on your GPU with ``tests/test_cdg_gradflow.py`` before you
trust any numbers. Recommend a first run with AMP disabled to isolate behaviour.
"""

from __future__ import annotations

import os

import torch


def cdg_beta() -> float:
    """Read the CDG deconfliction strength from env var ``CDG_BETA`` (default 0.0 = baseline).

    ``0.0`` reproduces the stock gradient-summation behaviour exactly. Typical sweep values are
    {0.25, 0.5, 1.0}. Set e.g. ``export CDG_BETA=0.5`` before training.
    """
    try:
        return min(1.0, max(0.0, float(os.getenv("CDG_BETA", "0.0"))))
    except (TypeError, ValueError):
        return 0.0


def das_w() -> float:
    """Read the DAS regulariser weight from env var ``DAS_W`` (default 0.0 = baseline).

    ``0.0`` disables DAS entirely (baseline). Typical sweep values are {0.1, 0.25, 0.5}.
    """
    try:
        return max(0.0, float(os.getenv("DAS_W", "0.0")))
    except (TypeError, ValueError):
        return 0.0


def deconflict_grads(g_m: torch.Tensor, g_o: torch.Tensor, beta: float, eps: float = 1e-12) -> torch.Tensor:
    """Per-location PCGrad-style deconfliction of two gradient tensors on shared features.

    Both ``g_m`` (one-to-many branch gradient) and ``g_o`` (one-to-one branch gradient, already
    scaled by the SGGB lambda through the bridge) have shape ``(B, C, H, W)``. The channel
    dimension is treated as the vector; conflict is measured independently at every spatial
    location and batch element via cosine sign.

    Returns the gradient that the shared feature tensor should receive:
        beta == 0 -> g_m + g_o                     (exact baseline)
        beta == 1 -> g_m_proj + g_o_proj           (full mutual PCGrad projection)
        0 < beta < 1 -> linear interpolation of the two.

    Only *conflicting* locations (negative cosine) are modified; non-conflicting locations always
    keep ``g_m + g_o`` regardless of beta.
    """
    baseline = g_m + g_o
    if beta <= 0.0:
        return baseline

    # dot product and squared norms per (B, H, W) over the channel dim
    dot = (g_m * g_o).sum(dim=1, keepdim=True)  # (B,1,H,W)
    conflict = dot < 0  # locations where the two branch gradients disagree
    if not torch.any(conflict):
        return baseline

    m_sq = (g_m * g_m).sum(dim=1, keepdim=True).clamp_min(eps)  # (B,1,H,W)
    o_sq = (g_o * g_o).sum(dim=1, keepdim=True).clamp_min(eps)  # (B,1,H,W)

    # symmetric projection: remove each vector's component along the other when in conflict
    g_m_proj = g_m - (dot / o_sq) * g_o
    g_o_proj = g_o - (dot / m_sq) * g_m
    deconflicted = g_m_proj + g_o_proj  # (B,C,H,W)

    # apply deconfliction only where there is conflict, and interpolate by beta
    out = torch.where(conflict, (1.0 - beta) * baseline + beta * deconflicted, baseline)
    return out


class CrossHeadDeconflict(torch.autograd.Function):
    """Identity fork on the shared features whose backward deconflicts the two branch gradients.

    Forward returns two identical views of ``x`` (one consumed by the o2m head, one by the o2o
    head via the SGGB bridge). Backward receives the two branch gradients *separately* as
    ``g_m`` and ``g_o`` and returns a single deconflicted gradient for ``x``.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, beta: float):
        """Return two identity views of ``x``; store ``beta`` for the backward pass."""
        ctx.beta = float(beta)
        # ``.view_as`` gives distinct output tensors that share storage; forward values unchanged.
        return x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(ctx, g_m: torch.Tensor, g_o: torch.Tensor):
        """Deconflict the o2m gradient ``g_m`` and the o2o gradient ``g_o``; return grad for ``x``."""
        # Guard against None (can happen if a branch is disconnected in some sub-graph).
        if g_m is None and g_o is None:
            return None, None
        if g_m is None:
            return g_o, None
        if g_o is None:
            return g_m, None
        g = deconflict_grads(g_m, g_o, ctx.beta)
        return g, None
