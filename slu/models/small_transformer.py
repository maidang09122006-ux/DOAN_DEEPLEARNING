"""Transformer encoder nhỏ, tự cài, học từ đầu (ablation A3, docs/spec_ablation_cuoi.md).

Chỉ thay khối BiLSTM của B1 bằng encoder kiểu XLM-R thu nhỏ; phần còn lại giữ nguyên:
  âm tiết -> Embedding(d) + Embedding vị trí -> LayerNorm -> Dropout -> N lớp encoder (post-LN) -> Dropout
    slot  : Linear(d -> #tag) -> CRF
    intent: attention pooling như B1 -> Linear(d -> #intent)
featurize() và collate() dùng lại của BiLSTMJoint.
"""
import math

import torch
from torch import nn

from slu.crf import CRF
from slu.data import Vocab
from slu.models.bilstm import BiLSTMJoint


class SelfAttention(nn.Module):
    """Multi-head self-attention: softmax(QKᵀ / √d_k) V. mask: (B, T) bool, True = token thật."""

    def __init__(self, d, heads, dropout):
        super().__init__()
        if d % heads:
            raise ValueError(f"d = {d} không chia hết cho {heads} head")
        self.h, self.dk = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = (f(x).view(B, T, self.h, self.dk).transpose(1, 2) for f in (self.q, self.k, self.v))   # (B, h, T, dk)
        score = q @ k.transpose(-1, -2) / math.sqrt(self.dk)                    # (B, h, T, T)
        score = score.masked_fill(~mask[:, None, None, :], -1e9)                # không nhìn vào padding
        return self.o((self.drop(score.softmax(-1)) @ v).transpose(1, 2).reshape(B, T, D))


class EncoderLayer(nn.Module):
    """Post-LN như XLM-R: x = LN(x + Attn(x));  x = LN(x + FFN(x))."""

    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        self.att = SelfAttention(d, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.ln1(x + self.drop(self.att(x, mask)))
        return self.ln2(x + self.drop(self.ffn(x)))


class SmallTransformerJoint(BiLSTMJoint):
    def __init__(self, cfg, labels, train_rows):
        nn.Module.__init__(self)                                                # không dựng LSTM của lớp cha
        m = cfg["model"]
        d, self.max_len = m.get("emb_dim", 200), m.get("max_len", 128)
        self.labels = labels
        self.vocab = Vocab(train_rows, min_freq=m.get("min_freq", 1))
        self.use_char, self.word_dropout = False, m.get("word_dropout", 0.0)
        self.emb = nn.Embedding(len(self.vocab.itos), d, padding_idx=0)
        self.pos = nn.Embedding(self.max_len, d)
        self.emb_ln = nn.LayerNorm(d)
        self.drop = nn.Dropout(m.get("dropout", 0.3))
        self.layers = nn.ModuleList(EncoderLayer(d, m.get("heads", 4), m.get("ffn", 512), m.get("layer_dropout", 0.1))
                                    for _ in range(m.get("layers", 2)))
        self.apply(self._init)
        # các đầu ra: cùng dạng và cùng khởi tạo mặc định như B1
        self.att_W = nn.Linear(d, d)
        self.att_v = nn.Linear(d, 1, bias=False)
        self.intent_head = nn.Linear(d, len(labels.intents))
        self.slot_head = nn.Linear(d, len(labels.tags))
        self.crf = CRF(len(labels.tags))

    @staticmethod
    def _init(mod):
        if isinstance(mod, (nn.Linear, nn.Embedding)):
            nn.init.normal_(mod.weight, 0.0, 0.02)
            if isinstance(mod, nn.Embedding) and mod.padding_idx is not None:
                nn.init.zeros_(mod.weight[mod.padding_idx])
            if isinstance(mod, nn.Linear):
                nn.init.zeros_(mod.bias)

    def forward(self, batch):
        ids, mask = batch["ids"], batch["mask"]
        T = ids.size(1)
        if T > self.max_len:
            raise ValueError(f"câu dài {T} âm tiết, vượt max_len = {self.max_len}")
        if self.training and self.word_dropout > 0:
            drop = (torch.rand(ids.shape, device=ids.device) < self.word_dropout) & mask
            ids = ids.masked_fill(drop, 1)                                      # 1 = <unk>
        h = self.drop(self.emb_ln(self.emb(ids) + self.pos(torch.arange(T, device=ids.device))))
        for layer in self.layers:
            h = layer(h, mask)
        h = self.drop(h)
        score = self.att_v(torch.tanh(self.att_W(h))).squeeze(-1).masked_fill(~mask, -1e9)
        alpha = torch.softmax(score, dim=1).unsqueeze(-1)
        return self.intent_head((alpha * h).sum(1)), self.slot_head(h), mask
