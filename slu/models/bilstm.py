"""B1 / B1+char: BiLSTM joint intent + slot, tự cài từ đầu (Liu & Lane 2016; char-CNN theo Ma & Hovy 2016).

Kiến trúc:
  âm tiết -> Embedding(200) [+ char-CNN(50)] -> Dropout -> BiLSTM 2 lớp (hidden mỗi chiều = H)
    slot  : Linear(2H -> #tag) -> CRF
    intent: attention pooling  α_t = softmax(vᵀ tanh(W h_t))  ->  c = Σ α_t h_t  -> Linear(2H -> #intent)
Interface chung với models/transformer.py:
  featurize(rows) -> list feat;  collate(feats) -> batch dict;  forward(batch) -> (intent_logits, emissions, mask)
"""
import torch
from torch import nn

from slu.crf import CRF
from slu.data import Vocab


class CharCNN(nn.Module):
    def __init__(self, n_chars, dim=50, filters=50, k=3):
        super().__init__()
        self.emb = nn.Embedding(n_chars, dim, padding_idx=0)
        self.conv = nn.Conv1d(dim, filters, k, padding=k // 2)

    def forward(self, chars):                       # (B, T, C)
        B, T, C = chars.shape
        x = self.emb(chars.view(B * T, C)).transpose(1, 2)      # (BT, dim, C)
        x = torch.relu(self.conv(x))
        x = x.masked_fill((chars.view(B * T, C) == 0).unsqueeze(1), -1e4).max(dim=2).values
        x = torch.where(x < -1e3, torch.zeros_like(x), x)        # token rỗng (pad) -> 0
        return x.view(B, T, -1)


class BiLSTMJoint(nn.Module):
    def __init__(self, cfg, labels, train_rows):
        super().__init__()
        m = cfg["model"]
        self.labels = labels
        self.vocab = Vocab(train_rows, min_freq=m.get("min_freq", 1))
        self.use_char = m.get("char_cnn", False)
        # word dropout (GĐ3, sửa lỗi rà soát 09/12): khi huấn luyện, thay âm tiết bằng <unk> với xác suất p
        # để vector <unk> được học; kênh ký tự vẫn thấy chữ thật
        self.word_dropout = m.get("word_dropout", 0.0)
        self.emb = nn.Embedding(len(self.vocab.itos), m.get("emb_dim", 200), padding_idx=0)
        in_dim = m.get("emb_dim", 200)
        if self.use_char:
            self.char = CharCNN(len(self.vocab.chars), m.get("char_dim", 50), m.get("char_filters", 50))
            in_dim += m.get("char_filters", 50)
        H = m.get("hidden", 256)
        self.drop = nn.Dropout(m.get("dropout", 0.3))
        self.lstm = nn.LSTM(in_dim, H, num_layers=m.get("layers", 2), batch_first=True,
                            bidirectional=True, dropout=m.get("dropout", 0.3))
        self.att_W = nn.Linear(2 * H, 2 * H)
        self.att_v = nn.Linear(2 * H, 1, bias=False)
        self.intent_head = nn.Linear(2 * H, len(labels.intents))
        self.slot_head = nn.Linear(2 * H, len(labels.tags))
        self.crf = CRF(len(labels.tags))
        if not m.get("use_crf", True):
            # ablation A2 (docs/spec_ablation_cuoi.md): CRF có mọi điểm chuyển = 0 và không học
            # => NLL = tổng cross-entropy từng token, Viterbi = argmax từng vị trí
            for p in self.crf.parameters():
                p.data.zero_()
                p.requires_grad_(False)

    # ---- dữ liệu ----
    def featurize(self, rows):
        out = []
        for r in rows:
            f = {"ids": self.vocab.ids(r["tokens"]),
                 "tags": [self.labels.tag_id(t) for t in r["tags"]],
                 "intent": self.labels.intent_id(r["intent"])}
            if self.use_char:
                f["chars"] = [self.vocab.char_ids(t) or [1] for t in r["tokens"]]
            out.append(f)
        return out

    def collate(self, feats):
        B, T = len(feats), max(len(f["ids"]) for f in feats)
        ids = torch.zeros(B, T, dtype=torch.long)
        tags = torch.zeros(B, T, dtype=torch.long)
        mask = torch.zeros(B, T, dtype=torch.bool)
        for i, f in enumerate(feats):
            n = len(f["ids"])
            ids[i, :n] = torch.tensor(f["ids"])
            tags[i, :n] = torch.tensor(f["tags"])
            mask[i, :n] = True
        batch = {"ids": ids, "tags": tags, "mask": mask,
                 "intent": torch.tensor([f["intent"] for f in feats])}
        if self.use_char:
            C = max(len(c) for f in feats for c in f["chars"])
            chars = torch.zeros(B, T, C, dtype=torch.long)
            for i, f in enumerate(feats):
                for j, c in enumerate(f["chars"]):
                    chars[i, j, :len(c)] = torch.tensor(c)
            batch["chars"] = chars
        return batch

    # ---- mô hình ----
    def forward(self, batch):
        ids = batch["ids"]
        if self.training and self.word_dropout > 0:
            drop = (torch.rand(ids.shape, device=ids.device) < self.word_dropout) & batch["mask"]
            ids = ids.masked_fill(drop, 1)                              # 1 = <unk>
        x = self.emb(ids)
        if self.use_char:
            x = torch.cat([x, self.char(batch["chars"])], dim=-1)
        mask = batch["mask"]
        lengths = mask.sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(x), lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        h = self.drop(h)
        score = self.att_v(torch.tanh(self.att_W(h))).squeeze(-1).masked_fill(~mask, -1e9)
        alpha = torch.softmax(score, dim=1).unsqueeze(-1)
        intent_logits = self.intent_head((alpha * h).sum(1))
        return intent_logits, self.slot_head(h), mask
