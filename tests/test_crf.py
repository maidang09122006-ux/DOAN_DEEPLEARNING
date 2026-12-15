"""Kiểm CRF bằng brute force trên chuỗi ngắn. Chạy: python -I -X utf8 tests/test_crf.py"""
import itertools, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from slu.crf import CRF

torch.manual_seed(0)
K, T = 3, 4
crf = CRF(K)
em = torch.randn(2, T, K)
mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
for b in range(2):
    L = int(mask[b].sum())
    scores = {}
    for path in itertools.product(range(K), repeat=L):
        tags = torch.tensor([list(path) + [0] * (T - L)])
        scores[path] = float(crf._score(em[b:b+1], tags, mask[b:b+1]))
    logZ = torch.logsumexp(torch.tensor(list(scores.values())), 0)
    assert abs(float(crf._logZ(em[b:b+1], mask[b:b+1])) - float(logZ)) < 1e-4, "logZ"
    best = max(scores, key=scores.get)
    assert crf.decode(em[b:b+1], mask[b:b+1])[0] == list(best), "viterbi"
print("PASS crf logZ + viterbi vs brute force")
