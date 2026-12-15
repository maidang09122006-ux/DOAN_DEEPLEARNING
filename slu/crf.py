"""Linear-chain CRF tự cài (batch_first). Dùng chung cho BiLSTM và Transformer.

emissions: (B, T, K); tags: (B, T); mask: (B, T) bool, mask[:, 0] phải True.
nll(): trung bình -log p(tags | x) trên batch.   decode(): Viterbi -> list list id.
"""
import torch
from torch import nn


class CRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.K = num_tags
        self.start = nn.Parameter(torch.empty(num_tags).uniform_(-0.1, 0.1))
        self.end = nn.Parameter(torch.empty(num_tags).uniform_(-0.1, 0.1))
        self.trans = nn.Parameter(torch.empty(num_tags, num_tags).uniform_(-0.1, 0.1))  # trans[i, j]: i -> j

    def _score(self, em, tags, mask):
        B, T, _ = em.shape
        ar = torch.arange(B, device=em.device)
        s = self.start[tags[:, 0]] + em[ar, 0, tags[:, 0]]
        for t in range(1, T):
            m = mask[:, t].float()
            s = s + (self.trans[tags[:, t - 1], tags[:, t]] + em[ar, t, tags[:, t]]) * m
        last = tags[ar, mask.long().sum(1) - 1]
        return s + self.end[last]

    def _logZ(self, em, mask):
        a = self.start + em[:, 0]                                   # (B, K)
        for t in range(1, em.size(1)):
            nxt = torch.logsumexp(a.unsqueeze(2) + self.trans.unsqueeze(0), dim=1) + em[:, t]
            a = torch.where(mask[:, t].unsqueeze(1), nxt, a)
        return torch.logsumexp(a + self.end, dim=1)

    def nll(self, em, tags, mask):
        return (self._logZ(em, mask) - self._score(em, tags, mask)).mean()

    @torch.no_grad()
    def decode(self, em, mask):
        B, T, K = em.shape
        score = self.start + em[:, 0]
        hist = []
        for t in range(1, T):
            s = score.unsqueeze(2) + self.trans.unsqueeze(0)       # (B, K, K)
            best, idx = s.max(dim=1)
            nxt = best + em[:, t]
            score = torch.where(mask[:, t].unsqueeze(1), nxt, score)
            hist.append(idx)
        score = score + self.end
        lengths = mask.long().sum(1).tolist()
        out = []
        for b in range(B):
            L = lengths[b]
            best = int(score[b].argmax())
            path = [best]
            for t in range(L - 1, 0, -1):
                best = int(hist[t - 1][b, best])
                path.append(best)
            out.append(path[::-1])
        return out
