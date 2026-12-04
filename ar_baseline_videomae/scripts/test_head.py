"""CPU self-test of the attention-pooling head (run from ar_baseline_videomae/; no data/download needed):
    python scripts/test_head.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.ar.model import VideoMAEVerbNoun

torch.manual_seed(0)
x = torch.randn(2, 16, 3, 224, 224)
m = VideoMAEVerbNoun("tiny-random", 16, 97, 300, head="attn", attn_heads=2).eval()
v, n = m(x)
assert v.shape == (2, 97) and n.shape == (2, 300), (v.shape, n.shape)

# 1) at initialisation the attention head must equal plain mean pooling + linear heads (zero-init proj)
f = m.features(x)
assert torch.allclose(v, m.verb_head(f), atol=1e-5) and torch.allclose(n, m.noun_head(f), atol=1e-5)
print("init == baseline features: ok")

# 2) after perturbing proj the output changes and gradients reach the pooling parameters
torch.nn.init.normal_(m.verb_pool.proj.weight, std=0.1)
m.eval()
assert not torch.allclose(m(x)[0], m.verb_head(m.features(x)), atol=1e-4)
m.train()
v2, n2 = m(x)
(v2.sum() + n2.sum()).backward()
for name in ("verb_pool.q", "verb_pool.kv.weight", "verb_pool.proj.weight", "noun_pool.proj.bias"):
    p = dict(m.named_parameters())[name]
    assert p.grad is not None, f"no grad for {name}"
print("gradients reach the pooling parameters: ok")

# 3) head_params contains the new parameters (so they get the head learning rate)
ids = {id(p) for p in m.head_params()}
assert all(id(p) in ids for p in list(m.verb_pool.parameters()) + list(m.noun_pool.parameters()))
base = VideoMAEVerbNoun("tiny-random", 16, 97, 300, head="linear").eval()
assert base(x)[0].shape == (2, 97)
print("all head tests passed")
