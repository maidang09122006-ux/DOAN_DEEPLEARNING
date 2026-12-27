"""Kiểm CRF bằng cách duyệt hết mọi chuỗi nhãn trên câu ngắn. Chạy: python -I -X utf8 tests/test_crf.py"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from slu.crf import CRF  # noqa: E402

K, T = 3, 4


def setup():
    torch.manual_seed(0)
    crf = CRF(K)
    em = torch.randn(2, T, K)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)      # câu 2 ngắn hơn: kiểm cả padding
    return crf, em, mask


@torch.no_grad()
def brute(crf, em, mask, b):
    """Điểm của mọi chuỗi nhãn của câu b."""
    L = int(mask[b].sum())
    return {p: crf._score(em[b:b + 1], torch.tensor([list(p) + [0] * (T - L)]), mask[b:b + 1]).item()
            for p in itertools.product(range(K), repeat=L)}


def test_logZ_matches_brute_force():
    crf, em, mask = setup()
    for b in range(2):
        want = torch.logsumexp(torch.tensor(list(brute(crf, em, mask, b).values())), 0).item()
        assert abs(crf._logZ(em[b:b + 1], mask[b:b + 1]).item() - want) < 1e-4


def test_viterbi_matches_brute_force():
    crf, em, mask = setup()
    want = [list(max(s, key=s.get)) for s in (brute(crf, em, mask, b) for b in range(2))]
    assert crf.decode(em, mask) == want


if __name__ == "__main__":
    test_logZ_matches_brute_force()
    test_viterbi_matches_brute_force()
    print("PASS crf logZ + viterbi vs brute force")
