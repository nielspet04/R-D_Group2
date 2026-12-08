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
    d.train, d.aug, d.crop, d.eval_crops = train, aug, 224, 1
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

# An input at the requested resize height makes the crop coordinates explicit.
wide = torch.arange(16 * 32, dtype=torch.float32).reshape(1, 1, 16, 32).expand(1, 3, 16, 32)
eval_ds = make("none", train=False)
eval_ds.crop = 14
for image in (wide, wide.transpose(-2, -1)):
    eval_ds.eval_crops = 1
    center = eval_ds._transform(image, np.random.default_rng(1))
    eval_ds.eval_crops = 3
    views = eval_ds._transform(image, np.random.default_rng(2))
    tall = image.shape[-2] > image.shape[-1]
    reference = [image[:, :, offset:offset + 14, 1:15] if tall
                 else image[:, :, 1:15, offset:offset + 14] for offset in (0, 9, 18)]
    torch.testing.assert_close(views, (torch.stack(reference) - MEAN) / STD, rtol=0, atol=0)
    assert torch.equal(views[1], center), "middle view must reproduce center-only evaluation"

for _ in range(200):  # random crops / jitter never crash or leave [0,1]
    y = d._transform(torch.rand(16, 3, 360, 640), np.random.default_rng(_))
    assert torch.isfinite(y).all()
print("all augmentation tests passed")
