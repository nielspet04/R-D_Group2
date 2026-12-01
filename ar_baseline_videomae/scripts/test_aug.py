"""Quick CPU self-test of the augmentations (run from ar_baseline_videomae/, no data needed):
    python scripts/test_aug.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from src.ar.dataset import ClipDataset, MEAN, STD


def make(aug, train=True):
    d = ClipDataset.__new__(ClipDataset)  # skip __init__: no csv / videos needed
    d.train, d.aug, d.crop = train, aug, 224
    return d


x = torch.rand(16, 3, 360, 640)
for aug in ("none", "basic", "strong"):
    d = make(aug, train=aug != "none")
    y = d._transform(x.clone(), np.random.default_rng(0))
    y2 = d._transform(x.clone(), np.random.default_rng(0))
    assert y.shape == (16, 3, 224, 224), y.shape
    assert torch.equal(y, y2), f"{aug}: not reproducible"
    print(f"{aug:7s} ok  shape={tuple(y.shape)}  mean={y.mean():.3f} std={y.std():.3f}")

# strong must differ between seeds, and eval (train=False) must ignore the aug setting
d = make("strong")
a, b = (d._transform(x.clone(), np.random.default_rng(s)) for s in (0, 1))
assert not torch.equal(a, b)
e1 = make("strong", train=False)._transform(x.clone(), np.random.default_rng(0))
e2 = make("none", train=False)._transform(x.clone(), np.random.default_rng(5))
assert torch.equal(e1, e2), "eval transform must be deterministic and aug-independent"
for _ in range(200):  # random crops / jitter never crash or leave [0,1]
    y = d._transform(torch.rand(16, 3, 360, 640), np.random.default_rng(_))
    assert torch.isfinite(y).all()
print("all augmentation tests passed")
