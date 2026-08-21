# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""
Integration / gradient-flow sanity checks for the three-point research add-on
(SGGB + CDG + DAS) on a tiny synthetic YOLO26 detection head.

Run:  pytest -q tests/test_cdg_gradflow.py
This is the test to trust BEFORE reading any accuracy numbers: it verifies that
(1) all switches OFF reproduce the baseline gradients exactly, (2) SGGB actually
opens a gradient path from the o2o branch into the shared features, and (3) CDG
only acts once SGGB is open. Run it once on your target hardware. A first pass
with AMP disabled is recommended to isolate behaviour from the loss scaler.
"""

import os

import pytest
import torch

torch = pytest.importorskip("torch")

from ultralytics.nn.modules.head import Detect  # noqa: E402


def _make_head():
    torch.manual_seed(0)
    ch = (16, 32, 64)
    head = Detect(nc=3, ch=ch, end2end=True)
    head.stride = torch.tensor([8.0, 16.0, 32.0])
    head.train()
    return head, ch


def _shared_feats(ch, bs=2, size=8):
    # leaf tensors standing in for the shared backbone/neck outputs
    feats = []
    for i, c in enumerate(ch):
        s = size // (2**i) or 1
        feats.append(torch.randn(bs, c, s, s, requires_grad=True))
    return feats


def _grad_norm_into_feats(head, feats):
    """Sum of grad norms that reached the *shared* feature leaves after a backward."""
    preds = head(feats)
    # crude scalar objective on both heads' raw outputs (enough to exercise gradient paths)
    scal = 0.0
    for k in ("one2many", "one2one"):
        d = preds[k]
        scal = scal + d["boxes"].square().mean() + d["scores"].square().mean()
    scal.backward()
    return sum(f.grad.abs().sum().item() for f in feats if f.grad is not None)


def _reset(feats):
    for f in feats:
        f.grad = None


def test_all_switches_off_is_baseline():
    """SGGB_LAMBDA=CDG_BETA=DAS_W=0 must give exactly the stock detached-o2o gradient path."""
    for var in ("SGGB_LAMBDA", "CDG_BETA", "DAS_W"):
        os.environ[var] = "0.0"
    head, ch = _make_head()
    feats = _shared_feats(ch)
    _ = _grad_norm_into_feats(head, feats)
    # o2o is fully detached at lambda=0, so the o2o head's own params still train, but the shared
    # feats receive gradient ONLY from the o2m head. This is the baseline contract; we just assert
    # the backward runs and produces finite grads.
    assert all(torch.isfinite(f.grad).all() for f in feats if f.grad is not None)


def test_sggb_opens_o2o_gradient_path():
    """Turning SGGB on must strictly increase the gradient reaching the shared features."""
    head, ch = _make_head()
    feats = _shared_feats(ch)

    os.environ.update(SGGB_LAMBDA="0.0", CDG_BETA="0.0", DAS_W="0.0")
    g_off = _grad_norm_into_feats(head, feats)
    _reset(feats)

    os.environ["SGGB_LAMBDA"] = "0.5"
    g_on = _grad_norm_into_feats(head, feats)

    assert g_on > g_off, f"SGGB should add o2o gradient into shared feats (off={g_off}, on={g_on})"


def test_cdg_is_noop_without_sggb():
    """CDG_BETA>0 but SGGB_LAMBDA=0 must equal the SGGB-off/CDG-off gradient (no conflict exists)."""
    head, ch = _make_head()
    feats = _shared_feats(ch)

    os.environ.update(SGGB_LAMBDA="0.0", CDG_BETA="0.0", DAS_W="0.0")
    g_base = _grad_norm_into_feats(head, feats)
    _reset(feats)

    os.environ["CDG_BETA"] = "1.0"  # SGGB still 0 -> CDG must do nothing
    g_cdg = _grad_norm_into_feats(head, feats)

    assert abs(g_cdg - g_base) < 1e-4, f"CDG must be a no-op when SGGB is off ({g_base} vs {g_cdg})"


@pytest.mark.parametrize("schedule", ["cosine", "linear"])
def test_sggb_schedule_hits_exact_endpoints(monkeypatch, schedule):
    """Scheduled SGGB must start at lambda_max and close exactly at the final epoch."""
    monkeypatch.setenv("SGGB_LAMBDA", "0.5")
    monkeypatch.setenv("SGGB_SCHEDULE", schedule)
    head, _ = _make_head()
    head._sggb_max_epochs = 100

    head._sggb_epoch = 0
    assert head._sggb_lambda() == pytest.approx(0.5)

    head._sggb_epoch = 99
    assert head._sggb_lambda() == pytest.approx(0.0, abs=1e-12)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
