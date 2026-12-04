"""Losses for the verb / noun heads.

kind = "ce"         plain cross-entropy (the baseline; identical to what train.py did before)
kind = "logit_adj"  logit-adjusted cross-entropy (Menon et al., 2021): during TRAINING add
                    tau * log(class prior) to the logits. At test time the raw logits are used,
                    so rare classes are no longer suppressed by the prior.
kind = "weighted"   class-balanced weights from the "effective number of samples"
                    (Cui et al., 2019): w_c = (1 - beta) / (1 - beta ** n_c).

Self-test (needs torch, no data):   python -m src.ar.losses
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

KINDS = ("ce", "logit_adj", "weighted")


def class_counts(labels, n_classes):
    """Number of training clips per class (labels < 0 are ignored)."""
    labels = torch.as_tensor(labels, dtype=torch.long)
    labels = labels[labels >= 0]
    return torch.bincount(labels, minlength=n_classes).float()


class VerbNounLoss:
    def __init__(self, kind, v_counts, n_counts, label_smoothing=0.1, tau=1.0, beta=0.999, min_count=10):
        if kind not in KINDS:
            raise ValueError(f"unknown loss {kind!r}, choose from {KINDS}")
        self.kind, self.ls = kind, label_smoothing
        self.v_adj = self.n_adj = self.v_w = self.n_w = None
        if kind == "logit_adj":
            self.v_adj = tau * torch.log(self._prior(v_counts, min_count))
            self.n_adj = tau * torch.log(self._prior(n_counts, min_count))
        elif kind == "weighted":
            self.v_w = self._effective_number_weights(v_counts, beta)
            self.n_w = self._effective_number_weights(n_counts, beta)

    @staticmethod
    def _prior(counts, min_count):
        # clamp so that unseen / very rare classes do not get an extreme adjustment
        c = counts.clamp(min=min_count)
        return c / c.sum()

    @staticmethod
    def _effective_number_weights(counts, beta):
        w = torch.zeros_like(counts)
        seen = counts > 0
        w[seen] = (1.0 - beta) / (1.0 - beta ** counts[seen])
        # rescale so the average weight over training clips is 1 (keeps the loss on the baseline scale)
        return w * counts.sum() / (w * counts).sum()

    def to(self, dev):
        for k in ("v_adj", "n_adj", "v_w", "n_w"):
            t = getattr(self, k)
            if t is not None:
                setattr(self, k, t.to(dev))
        return self

    def __call__(self, vl, nl, v, n):
        if self.kind == "logit_adj":
            vl, nl = vl + self.v_adj, nl + self.n_adj
        return (F.cross_entropy(vl, v, weight=self.v_w, label_smoothing=self.ls)
                + F.cross_entropy(nl, n, weight=self.n_w, label_smoothing=self.ls))


if __name__ == "__main__":  # quick self-test
    torch.manual_seed(0)
    nv, nn_, b = 6, 9, 32
    vc = torch.tensor([500., 200., 50., 10., 3., 0.])
    nc = torch.tensor([300., 200., 100., 80., 40., 20., 10., 2., 0.])
    vl, nl = torch.randn(b, nv, requires_grad=True), torch.randn(b, nn_, requires_grad=True)
    v, n = torch.randint(0, 5, (b,)), torch.randint(0, 8, (b,))

    base = F.cross_entropy(vl, v, label_smoothing=0.1) + F.cross_entropy(nl, n, label_smoothing=0.1)
    ce = VerbNounLoss("ce", vc, nc)(vl, nl, v, n)
    assert torch.allclose(base, ce), "ce must equal the old baseline loss"

    la0 = VerbNounLoss("logit_adj", vc, nc, tau=0.0)(vl, nl, v, n)
    assert torch.allclose(base, la0), "logit_adj with tau=0 must equal ce"

    for kind in ("logit_adj", "weighted"):
        crit = VerbNounLoss(kind, vc, nc)
        loss = crit(vl, nl, v, n)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(vl.grad).all() and torch.isfinite(nl.grad).all()
        print(f"{kind:10s} loss {float(loss):.4f}  (ce {float(base):.4f})")

    w = VerbNounLoss("weighted", vc, nc).v_w
    avg = float((w * vc).sum() / vc.sum())
    assert abs(avg - 1.0) < 1e-5, avg
    assert w[3] > w[0] and w[5] == 0, "rare classes must weigh more; unseen class gets 0"
    print("losses self-test OK")
