"""B2 / B3: JointBERT+CRF với encoder pretrained (XLM-R, PhoBERT).

Theo JointBERT (Chen et al. 2019) / bản cài JointIDSF (Dao et al. 2021):
  intent: pooled output -> Dropout -> Linear
  slot  : hidden của SUBWORD ĐẦU TIÊN mỗi từ -> Dropout -> Linear -> CRF
  loss  = c * CE_intent + (1 - c) * NLL_CRF
Khác bản gốc (ghi rõ khi báo cáo): CRF chạy trên chuỗi mức từ (gom subword đầu), không chạy
trên toàn chuỗi subword như monologg/JointBERT. Về nhãn hai cách tương đương.

PhoBERT cần câu đã tách từ (`word_segment: true`): tách bằng underthesea, nhãn của từ = nhãn âm tiết
đầu; khi chấm, dự đoán được trải ngược về mức âm tiết (B -> B I I..., I -> I I..., O -> O O...).
"""
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from slu.crf import CRF


class TransformerJoint(nn.Module):
    def __init__(self, cfg, labels):
        super().__init__()
        m = cfg["model"]
        self.labels = labels
        self.name = m["pretrained"]
        self.word_segment = m.get("word_segment", False)
        self.max_len = m.get("max_len", 128)
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.enc = AutoModel.from_pretrained(self.name)
        H = self.enc.config.hidden_size
        self.drop = nn.Dropout(m.get("dropout", 0.1))
        self.intent_head = nn.Linear(H, len(labels.intents))
        self.slot_head = nn.Linear(H, len(labels.tags))
        self.crf = CRF(len(labels.tags))
        self._cache = {}
        self.seg_stats = {"sent": 0, "fallback": 0, "boundary_conflict": 0}

    # ---------- tách từ (PhoBERT) ----------
    def _words(self, tokens):
        if not self.word_segment:
            return [[t] for t in tokens]
        from underthesea import word_tokenize
        self.seg_stats["sent"] += 1
        if self.tok.mask_token in tokens:
            # GĐ3 value mask: không đưa token mask qua underthesea (nó cắt "<mask>" thành "<", "mask", ">");
            # tách từng đoạn giữa các token mask, token mask đứng riêng thành 1 từ
            words, chunk = [], []
            for t in tokens + [self.tok.mask_token]:
                if t == self.tok.mask_token:
                    if chunk:
                        words += [w.split() for w in word_tokenize(" ".join(chunk))]
                    words.append([t])
                    chunk = []
                else:
                    chunk.append(t)
            words = words[:-1]
        else:
            words = [w.split() for w in word_tokenize(" ".join(tokens))]
        if [s for w in words for s in w] != tokens:
            self.seg_stats["fallback"] += 1
            return [[t] for t in tokens]
        return words

    def _wp(self, text):
        if text not in self._cache:
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            self._cache[text] = ids or [self.tok.unk_token_id]
        return self._cache[text]

    def featurize(self, rows):
        out = []
        for r in rows:
            words = self._words(r["tokens"])
            ids, first, wtags, pos = [self.tok.cls_token_id], [], [], 0
            for w in words:
                sub = self._wp("_".join(w) if self.word_segment else w[0])
                if len(ids) + len(sub) >= self.max_len - 1:
                    break                                   # cắt bớt: các từ còn lại sẽ được gán O
                first.append(len(ids))
                ids += sub
                syl_tags = r["tags"][pos:pos + len(w)]
                t0 = syl_tags[0]
                expanded = ["O"] * len(syl_tags) if t0 == "O" else [t0] + ["I-" + t0[2:]] * (len(syl_tags) - 1)
                if expanded != syl_tags:                    # ranh giới từ cắt ngang span gold
                    self.seg_stats["boundary_conflict"] += 1
                wtags.append(self.labels.tag_id(syl_tags[0]))
                pos += len(w)
            ids.append(self.tok.sep_token_id)
            out.append({"ids": ids, "first": first, "tags": wtags, "intent": self.labels.intent_id(r["intent"]),
                        "n_syll": [len(w) for w in words], "n_tok": len(r["tokens"])})
        return out

    def collate(self, feats):
        B = len(feats)
        T = max(len(f["ids"]) for f in feats)
        W = max(len(f["first"]) for f in feats)
        ids = torch.full((B, T), self.tok.pad_token_id, dtype=torch.long)
        att = torch.zeros(B, T, dtype=torch.long)
        first = torch.zeros(B, W, dtype=torch.long)
        tags = torch.zeros(B, W, dtype=torch.long)
        mask = torch.zeros(B, W, dtype=torch.bool)
        for i, f in enumerate(feats):
            ids[i, :len(f["ids"])] = torch.tensor(f["ids"])
            att[i, :len(f["ids"])] = 1
            n = len(f["first"])
            first[i, :n] = torch.tensor(f["first"])
            tags[i, :n] = torch.tensor(f["tags"])
            mask[i, :n] = True
        return {"ids": ids, "att": att, "first": first, "tags": tags, "mask": mask,
                "intent": torch.tensor([f["intent"] for f in feats])}

    def forward(self, batch):
        out = self.enc(input_ids=batch["ids"], attention_mask=batch["att"])
        seq = out.last_hidden_state
        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            pooled = seq[:, 0]
        H = seq.size(-1)
        word_h = seq.gather(1, batch["first"].unsqueeze(-1).expand(-1, -1, H))
        return self.intent_head(self.drop(pooled)), self.slot_head(self.drop(word_h)), batch["mask"]

    def postprocess(self, feats, word_tags):
        """Trải dự đoán mức từ về mức âm tiết; phần bị cắt (quá max_len) gán O."""
        out = []
        for f, wt in zip(feats, word_tags):
            syl = []
            for t, n in zip(wt, f["n_syll"]):
                if t == "O":
                    syl += ["O"] * n
                else:
                    syl += [t] + ["I-" + t[2:]] * (n - 1)
            syl += ["O"] * (f["n_tok"] - len(syl))
            out.append(syl)
        return out
