# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
CPU unit tests for the CDG (Cross-head Deconfliction of Gradients) core math.

Run:  pytest -q tests/test_cdg_math.py
These require only torch (CPU is fine) and validate the projection algebra + the on/off contract.
"""

import torch

from ultralytics.utils.cdg import CrossHeadDeconflict, deconflict_grads


def _rand(shape=(2, 8, 3, 3)):
    torch.manual_seed(0)
    return torch.randn(*shape), torch.randn(*shape)


def test_beta_zero_is_exact_sum():
    """beta == 0 must reproduce the plain gradient sum bit-for-bit (baseline contract)."""
    gm, go = _rand()
    out = deconflict_grads(gm, go, beta=0.0)
    assert torch.equal(out, gm + go)


def test_full_projection_removes_conflict():
    """At conflicting locations, beta == 1 projection must yield non-negative cosine."""
    gm, go = _rand()
    dot = (gm * go).sum(1, keepdim=True)
    conflict = dot < 0
    m2 = (gm * gm).sum(1, keepdim=True).clamp_min(1e-12)
    o2 = (go * go).sum(1, keepdim=True).clamp_min(1e-12)
    gmp = gm - (dot / o2) * go
    gop = go - (dot / m2) * gm
    new_dot = (gmp * gop).sum(1, keepdim=True)
    assert bool((new_dot[conflict] >= -1e-6).all())


def test_nonconflict_locations_unchanged():
    """Locations with non-negative cosine are never modified, for any beta."""
    gm, go = _rand()
    out = deconflict_grads(gm, go, beta=1.0)
    dot = (gm * go).sum(1, keepdim=True)
    nonconf = (dot >= 0).expand_as(out)
    assert torch.allclose(out[nonconf], (gm + go)[nonconf])


def test_beta_interpolates():
    """0 < beta < 1 linearly interpolates between baseline sum and full deconfliction."""
    gm, go = _rand()
    dot = (gm * go).sum(1, keepdim=True)
    conflict = dot < 0
    m2 = (gm * gm).sum(1, keepdim=True).clamp_min(1e-12)
    o2 = (go * go).sum(1, keepdim=True).clamp_min(1e-12)
    dec = (gm - (dot / o2) * go) + (go - (dot / m2) * gm)
    expect = torch.where(conflict, 0.5 * (gm + go) + 0.5 * dec, gm + go)
    assert torch.allclose(deconflict_grads(gm, go, beta=0.5), expect)


def test_sggb_off_is_noop():
    """When the o2o gradient is zero (SGGB lambda == 0), CDG returns the o2m gradient unchanged."""
    gm, _ = _rand()
    out = deconflict_grads(gm, torch.zeros_like(gm), beta=1.0)
    assert torch.equal(out, gm)


def test_function_backward_matches_deconflict():
    """The autograd Function backward must equal deconflict_grads on the two branch gradients."""
    x = torch.randn(2, 8, 3, 3, requires_grad=True)
    a, b = CrossHeadDeconflict.apply(x, 1.0)
    # craft two known upstream gradients by using dot products with fixed cotangents
    gm = torch.randn_like(a)
    go = torch.randn_like(b)
    (a * gm.detach()).sum().add((b * go.detach()).sum()).backward()
    assert torch.allclose(x.grad, deconflict_grads(gm, go, beta=1.0), atol=1e-6)
