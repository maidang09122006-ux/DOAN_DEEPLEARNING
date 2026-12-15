"""P0-A2: hình kiến trúc K1–K3 cho chương 2, vẽ bằng code, dùng số thật từ checkpoint / dự đoán dev.

Spec: docs/spec_p0a_training_dynamics.md §8 (A2). Không train, không cần GPU, KHÔNG đọc file test.

Chạy:  python -I -X utf8 scripts/arch_figures.py [--out docs/fig/arch] [--fmt png,svg] [--example-id ...]
Ra:    docs/fig/arch/K1..K3.{png,svg}, docs/arch_figures.md
Mã thoát 1 nếu một kiểm tra (kích thước, số tham số, dự đoán tái tạo, trần tách từ) không khớp.

Số trên hình đều lấy từ:
  - shape trong checkpoint seed 42 (vocab, số lớp, d, FFN, số nhãn);
  - forward thật của B1wd seed 42 trên câu ví dụ (trọng số attention α_t, dự đoán);
  - pred_dev.jsonl của B2/B3 seed 42; underthesea (cài sẵn, model đi kèm gói) cho tách từ.
Ranh giới subword KHÔNG vẽ theo tokenizer thật (máy không có tokenizer XLM-R/PhoBERT): hình ghi rõ là sơ đồ.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import training_dynamics as td          # noqa: E402  (dùng chung: chặn test, nạp run, đếm tham số, lưu hình)

ROOT = td.ROOT
INK, INK2, GRID, COLOR = td.INK, td.INK2, td.GRID, td.COLOR
EXAMPLE_ID = "6484941519e040a5ba5e4b5e"          # "kiểm tra đèn tròn trong nhà giữ đồ" (dev)
CONFLICT_ID = "648ddc4a4c840268fb3e3223"         # "làm ơn hãy đóng cửa ngoài cổng lại": từ "đóng_cửa" cắt ngang span device
# docs/gd2_results.md §7 mục 3 ghi "trần 97,9, ranh giới từ cắt ngang span ở khoảng 137/1.415 câu".
# Tính lại (A2): 97,9 đúng; 137 thực ra là số câu FALLBACK (underthesea tách lệch âm tiết, vd. "77%" -> "77 %"),
# còn số câu bị cắt ngang span là 65. Kiểm tra dưới đây khóa cả hai nghĩa.
EXPECT = {"b3_ceiling_dev": 97.9, "b3_fallback_sent": 137}
FILL, BAND = "#ffffff", "#f3f3f3"


def vn_int(n):
    return f"{n:,}".replace(",", ".")


def tint(hex_, t):
    """Pha màu họ với trắng: t = 1 giữ nguyên, t = 0 trắng."""
    c = [int(hex_[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 - (255 - v) * t):02x}" for v in c)


# ---------------------------------------------------------------- số liệu
def run_dir(fams, fam, seed):
    for r in fams.get(fam, []):
        if r["seed"] == seed:
            return r
    raise SystemExit(f"Thiếu run {fam} seed {seed}")


def read_pred(d, ex_id):
    for r in td.read_jsonl(d / "pred_dev.jsonl"):
        if r["id"] == ex_id:
            return r
    raise SystemExit(f"Không thấy {ex_id} trong {d / 'pred_dev.jsonl'}")


def lstm_params(inp, H, layers=2):
    """nn.LSTM hai chiều: mỗi hướng 4H(in + H) + 8H (2 bias)."""
    n, d = 0, inp
    for _ in range(layers):
        n += 2 * (4 * H * (d + H) + 8 * H)
        d = 2 * H
    return n


def head_params(d, n_int, n_tag, attention):
    att = (d * d + d + d) if attention else 0                     # W (có bias) + v (không bias)
    return att + (d * n_int + n_int) + (d * n_tag + n_tag) + (n_tag * n_tag + 2 * n_tag)


def tf_breakdown(V, P, d, f, layers):
    """Đếm tham số encoder kiểu RoBERTa theo công thức (post-LN, 1 token type)."""
    emb = V * d + P * d + 1 * d + 2 * d                          # token + vị trí + token type + LayerNorm
    att = 4 * (d * d + d)                                         # Q, K, V, O
    ffn = (d * f + f) + (f * d + d)
    ln = 2 * (2 * d)                                              # LN sau attention, LN sau FFN
    layer = att + ffn + ln
    return {"embedding": emb, "token_emb": V * d, "attention": att, "ffn": ffn, "layernorm": ln, "layer": layer,
            "layers": layer * layers, "pooler": d * d + d, "encoder": layer * layers + d * d + d}


def b1_facts(run, train, ex):
    """Forward thật của B1wd trên câu ví dụ: α_t, intent, tag (eval mode, như lúc chấm)."""
    import torch
    from torch import nn
    from slu.data import Labels
    from slu.models.bilstm import BiLSTMJoint
    labels = Labels(train)
    lj = json.loads((run["dir"] / "labels.json").read_text(encoding="utf-8"))
    model = BiLSTMJoint(run["cfg"], labels, train)
    sd = td.torch_load(run["dir"] / "model.pt")
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    model.eval()
    b = model.collate(model.featurize([ex]))
    with torch.no_grad():
        x, mask = model.emb(b["ids"]), b["mask"]                     # chép đúng forward() để lấy α
        packed = nn.utils.rnn.pack_padded_sequence(x, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
        h, _ = model.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        score = model.att_v(torch.tanh(model.att_W(h))).squeeze(-1).masked_fill(~mask, -1e9)
        alpha = torch.softmax(score, dim=1)[0]
        il, em, mk = model(b)
        prob = torch.softmax(il, -1)[0]
        tags = [labels.tags[i] for i in model.crf.decode(em, mk)[0]]
    m = run["cfg"]["model"]
    return {"alpha": [round(a, 4) for a in alpha.tolist()], "alpha_sum": float(alpha.sum()),
            "intent": labels.intents[int(prob.argmax())], "intent_prob": float(prob.max()), "tags": tags,
            "labels_match": lj == labels.to_dict(), "vocab": len(model.vocab.itos), "chars": len(model.vocab.chars),
            "n_int": len(labels.intents), "n_tag": len(labels.tags), "emb": m["emb_dim"], "H": m["hidden"],
            "layers": m["layers"], "dropout": m["dropout"], "word_dropout": m.get("word_dropout", 0.0),
            "unk_ids": int((b["ids"] == 1).sum()), "params": td.param_groups(sd)}


def enc_facts(run):
    sd = td.torch_load(run["dir"] / "model.pt")
    layers = {int(m.group(1)) for k in sd for m in [re.search(r"encoder\.layer\.(\d+)\.", k)] if m}
    m = run["cfg"]["model"]
    return {"vocab": sd["enc.embeddings.word_embeddings.weight"].shape[0],
            "d": sd["enc.embeddings.word_embeddings.weight"].shape[1],
            "pos": sd["enc.embeddings.position_embeddings.weight"].shape[0],
            "layers": len(layers), "ffn": sd["enc.encoder.layer.0.intermediate.dense.weight"].shape[0],
            "n_int": sd["intent_head.weight"].shape[0], "n_tag": sd["slot_head.weight"].shape[0],
            "dropout": m.get("dropout", 0.1), "pretrained": m["pretrained"],
            "word_segment": m.get("word_segment", False), "params": td.param_groups(sd),
            "c": run["cfg"]["train"]["intent_loss_coef"]}


def segment(tokens):
    """Giống TransformerJoint._words (câu sạch, không có token mask): fallback về âm tiết nếu tách lệch."""
    from underthesea import word_tokenize
    words = [w.split() for w in word_tokenize(" ".join(tokens))]
    if [s for w in words for s in w] != tokens:
        return [[t] for t in tokens], True
    return words, False


def seg_ceiling(dev):
    """Trần Slot F1 dev của B3 do tách từ: nhãn mức từ = nhãn âm tiết đầu (như featurize), rồi trải ngược
    (như postprocess), chấm với gold âm tiết. Bỏ qua cắt max_len (câu dev dài nhất 47 âm tiết)."""
    from slu.metrics import prf
    from slu.metrics import strict_spans
    gold, oracle, n_conf, n_fb, n_words, n_syl, n_lost = [], [], 0, 0, 0, 0, 0
    for r in dev:
        words, fb = segment(r["tokens"])
        n_fb += fb
        pos, out, conf = 0, [], False
        for w in words:
            syl = r["tags"][pos:pos + len(w)]
            t0 = syl[0]
            exp = ["O"] * len(syl) if t0 == "O" else [t0] + ["I-" + t0[2:]] * (len(syl) - 1)
            conf |= exp != syl
            out += exp
            pos += len(w)
        n_conf += conf
        n_lost += bool(set(strict_spans(r["tags"])) - set(strict_spans(out)))
        n_words += len(words)
        n_syl += len(r["tokens"])
        gold.append(r["tags"])
        oracle.append(out)
    return {"f1": 100 * prf(gold, oracle)[2], "conflict_sent": n_conf, "fallback_sent": n_fb, "lost_sent": n_lost,
            "n_sent": len(dev), "syl_per_word": n_syl / n_words}


# ---------------------------------------------------------------- vẽ: nguyên tố (đơn vị = inch)
def canvas(plt, W, H, y0=0.0):
    fig = plt.figure(figsize=(W, H - y0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(y0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def rbox(ax, x0, y0, w, h, fc=FILL, ec=INK2, lw=0.8, ls="-", r=0.05, z=2):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def stack(ax, x0, y0, w, h, fc=BAND, n=1):
    """Băng có 'bóng' phía sau = nhiều lớp chồng nhau."""
    for k in range(n, 0, -1):
        rbox(ax, x0 + 0.06 * k, y0 + 0.06 * k, w, h, fc=fc, ec=INK2, lw=0.6, z=1)
    rbox(ax, x0, y0, w, h, fc=fc, ec=INK2, lw=0.8, z=1.5)


def txt(ax, x, y, s, size=7.5, color=INK, ha="center", va="center", weight="normal", z=6, **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)


def arr(ax, p, q, color=INK2, lw=0.8, ls="-", rad=0.0, head=True, z=3):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>" if head else "-", mutation_scale=6, lw=lw, ls=ls,
                                 color=color, shrinkA=0, shrinkB=0, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}"))


def chip(ax, x, y, s, w=0.5, h=0.26, fc=FILL, ec=INK2, size=7.5, weight="normal", color=INK, ls="-", lw=0.8):
    rbox(ax, x - w / 2, y, w, h, fc=fc, ec=ec, ls=ls, lw=lw, r=0.04, z=4)
    txt(ax, x, y + h / 2, s, size=size, weight=weight, color=color)


def vec(ax, x, y, w=0.16, h=0.3, fcs=("#cccccc",) * 4):
    """Vector dạng cột ô (minh họa)."""
    from matplotlib.patches import Rectangle
    n = len(fcs)
    for i, c in enumerate(fcs):
        ax.add_patch(Rectangle((x - w / 2, y + i * h / n), w, h / n, fc=c, ec=FILL, lw=0.6, zorder=4))


def wrap2(s, maxc):
    """Ngắt chuỗi thành tối đa 2 dòng cân nhau nếu dài hơn maxc ký tự."""
    if len(s) <= maxc:
        return s
    w = s.split()
    k = min(range(1, len(w)), key=lambda i: abs(len(" ".join(w[:i])) - len(" ".join(w[i:]))))
    return " ".join(w[:k]) + "\n" + " ".join(w[k:])


def iob_chips(ax, xs, tags, y, w=0.4):
    for x, t in zip(xs, tags):
        chip(ax, x, y, t[0], w=w, fc=FILL if t == "O" else "#e6e6e6", color=INK2 if t == "O" else INK,
             weight="normal" if t == "O" else "bold")


def brackets(ax, xs, tags, y, half=0.2):
    from slu.metrics import strict_spans
    for typ, s, e in strict_spans(tags):
        x0, x1 = xs[s] - half, xs[e - 1] + half
        ax.plot([x0, x0, x1, x1], [y - 0.06, y, y, y - 0.06], color=INK, lw=0.8, zorder=5,
                solid_joinstyle="miter")
        txt(ax, (x0 + x1) / 2, y + 0.12, typ, size=7.5)


def crf_chain(ax, xs, y, r=0.065):
    from matplotlib.patches import Circle
    for i, x in enumerate(xs):
        ax.add_patch(Circle((x, y), r, fc=FILL, ec=INK, lw=0.8, zorder=5))
        if i:
            arr(ax, (xs[i - 1] + r, y), (x - r, y), color=INK, lw=0.7)


def legend_item(ax, x, y, color, s, size=7.2):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x, y - 0.045), 0.09, 0.09, fc=color, ec="none", zorder=6))
    txt(ax, x + 0.13, y, s, size=size, ha="left")


# ---------------------------------------------------------------- K1: tổng quan joint
def fig_k1(plt, ex, pred, c_b1, c_tf, out, fmts):
    W, H = 7.0, 4.5
    fig, ax = canvas(plt, W, H, y0=-0.35)
    n = len(ex["tokens"])
    xs = [0.5 + 0.6 * i for i in range(n)]
    L, R = 0.15, 5.05                                    # khối trái (slot), cột phải (intent) 5.3–6.95
    cx = 6.125
    for x, t in zip(xs, ex["tokens"]):
        chip(ax, x, 0.25, t, w=0.54)
        arr(ax, (x, 0.51), (x, 0.72))
    rbox(ax, L, 0.72, R - L, 0.6, fc=BAND, z=1)
    txt(ax, (L + R) / 2, 1.14, "Encoder dùng chung (shared encoder)", size=8, weight="bold")
    for x, fam, s in ((0.45, "B1", "B1: Embedding + BiLSTM"), (2.3, "B2", "B2: XLM-R base"),
                      (3.6, "B3", "B3: PhoBERT base")):
        legend_item(ax, x, 0.9, COLOR[fam], s)
    for i, x in enumerate(xs):
        arr(ax, (x, 1.32), (x, 1.5))
        chip(ax, x, 1.5, f"$h_{i + 1}$", w=0.4, h=0.28, size=8)
        arr(ax, (x, 1.78), (x, 2.0))
    # nhánh intent
    arr(ax, (xs[-1] + 0.2, 1.64), (5.3, 1.64))
    rbox(ax, 5.3, 1.3, 1.65, 0.62)
    txt(ax, cx, 1.76, "Gộp cả câu → vector $c$", size=7.5, weight="bold")
    txt(ax, cx, 1.5, "B1: attention pooling\nB2/B3: pooler trên <s>", size=6.8, color=INK2, linespacing=1.25)
    arr(ax, (cx, 1.92), (cx, 2.18))
    rbox(ax, 5.3, 2.18, 1.65, 0.46)
    txt(ax, cx, 2.41, f"Linear + softmax\n{pred['n_int']} intent", size=7.5, linespacing=1.3)
    arr(ax, (cx, 2.64), (cx, 2.88))
    rbox(ax, 5.3, 2.88, 1.65, 0.64, ec=INK, lw=1.1)
    txt(ax, cx, 3.38, "Intent dự đoán", size=6.8, color=INK2)
    txt(ax, cx, 3.11, wrap2(ex["intent"], 20), size=8, weight="bold", linespacing=1.15)
    # nhánh slot
    rbox(ax, L, 2.0, R - L, 0.32)
    txt(ax, (L + R) / 2, 2.16, f"Linear → điểm emission: {pred['n_tag']} nhãn cho mỗi âm tiết")
    for x in xs:
        arr(ax, (x, 2.32), (x, 2.55))
    rbox(ax, L, 2.55, R - L, 0.62, fc=BAND, z=1)
    crf_chain(ax, xs, 2.74)
    txt(ax, (L + R) / 2, 3.02, f"CRF tuyến tính: emission + điểm chuyển nhãn ({pred['n_tag']} × {pred['n_tag']})"
        " → giải mã Viterbi")
    for x in xs:
        arr(ax, (x, 3.17), (x, 3.33))
    iob_chips(ax, xs, ex["tags"], 3.33)
    brackets(ax, xs, ex["tags"], 3.74)
    txt(ax, L, 4.2, "Nhãn slot dự đoán (IOB2: B = đầu span, I = trong span, O = ngoài)", size=7, color=INK2,
        ha="left")
    # loss
    rbox(ax, 5.3, 3.72, 1.65, 0.7, ec=INK2, ls=(0, (3, 2)))
    txt(ax, cx, 4.27, "Hàm loss khi huấn luyện", size=6.8, color=INK2)
    txt(ax, cx, 4.04, r"$L = c\,\mathrm{CE}_{\mathrm{intent}} + (1-c)\,\mathrm{NLL}_{\mathrm{CRF}}$", size=7.2)
    txt(ax, cx, 3.84, f"c = {td.vn(c_b1, 1)} (B1) · {td.vn(c_tf, 2)} (B2/B3)", size=6.8, color=INK2)
    arr(ax, (cx, 3.52), (cx, 3.72), ls=(0, (2, 2)))
    arr(ax, (R, 2.95), (5.3, 3.9), ls=(0, (2, 2)), rad=-0.25)
    txt(ax, L, -0.08, f"Câu dev thật “{' '.join(ex['tokens'])}” ({n} âm tiết).", size=6.8, color=INK2, ha="left")
    txt(ax, L, -0.25, "Nhãn trên hình là dự đoán của B1wd, B2 và B3 (seed 42); cả ba trùng nhãn gold.",
        size=6.8, color=INK2, ha="left")
    td.save(fig, out, "K1_tong_quan_joint", fmts)
    plt.close(fig)


# ---------------------------------------------------------------- K2: B1 BiLSTM + attention + CRF
def fig_k2(plt, ex, f, out, fmts):
    W, H = 7.0, 6.05
    fig, ax = canvas(plt, W, H, y0=-0.45)
    n = len(ex["tokens"])
    xs = [0.45 + 0.55 * i for i in range(n)]
    L, R = 0.12, 4.63
    cL, cR = 4.85, 6.95
    cx = (cL + cR) / 2
    c1, c2, c3 = tint(COLOR["B1"], 0.75), tint(COLOR["B1"], 0.45), tint(COLOR["B1"], 0.2)
    p = f["params"]
    for x, t in zip(xs, ex["tokens"]):
        chip(ax, x, 0.25, t, w=0.5)
        arr(ax, (x, 0.51), (x, 0.74))
    # embedding
    rbox(ax, L, 0.68, R - L, 0.66, fc=BAND, z=1)
    txt(ax, L + 0.1, 1.2, f"Embedding âm tiết {vn_int(f['vocab'])} × {f['emb']}", ha="left", weight="bold")
    for x in xs:
        vec(ax, x, 0.76, h=0.3, fcs=(c2, c2, c2, c2))
    # ghi chú tùy chọn (nét đứt)
    rbox(ax, cL, 0.72, cR - cL, 0.58, ls=(0, (3, 2)))
    txt(ax, cL + 0.08, 1.01, f"Word dropout (wd), chỉ khi train:\nmỗi âm tiết → <unk> với p = "
        f"{td.vn(f['word_dropout'], 1)},\nđể vector <unk> cũng được học", size=6.8, ha="left", linespacing=1.3)
    arr(ax, (R, 1.01), (cL, 1.01), ls=(0, (2, 2)), head=False)
    rbox(ax, cL, 0.0, cR - cL, 0.6, ls=(0, (3, 2)))
    txt(ax, cL + 0.08, 0.3, f"B1c: thêm char-CNN cho mỗi âm tiết:\nký tự ({f['chars']} loại) → embedding 50 chiều"
        f"\n→ Conv1d k = 3, 50 bộ lọc → max-pool\n→ BiLSTM nhận {f['emb']} + 50 = {f['emb'] + 50} chiều",
        size=6.6, ha="left", linespacing=1.25)
    arr(ax, (cL, 0.45), (R - 0.02, 0.8), ls=(0, (2, 2)), rad=0.15)
    # BiLSTM
    for x in xs:
        arr(ax, (x, 1.06), (x, 1.52))
    stack(ax, L, 1.52, R - L, 1.08)
    txt(ax, L + 0.1, 2.46, f"BiLSTM {f['layers']} lớp (vẽ 1 lớp) · {f['H']} chiều mỗi hướng · dropout "
        f"{td.vn(f['dropout'], 1)}", ha="left", weight="bold")
    txt(ax, L + 0.1, 2.25, r"$h_t = [\overrightarrow{h}_t\,;\,\overleftarrow{h}_t] \in \mathbb{R}^{%d}$"
        r" (nối hai hướng)" % (2 * f["H"]), size=7, color=INK2, ha="left")
    for y, fc, d in ((1.6, c2, 1), (1.86, c3, -1)):
        for i, x in enumerate(xs):
            rbox(ax, x - 0.15, y, 0.3, 0.18, fc=fc, ec=INK2, lw=0.6, r=0.03, z=4)
            if i:
                a, b = (xs[i - 1] + 0.15, x - 0.15) if d > 0 else (x - 0.15, xs[i - 1] + 0.15)
                arr(ax, (a, y + 0.09), (b, y + 0.09), color=INK, lw=0.6)
    for x in xs:
        arr(ax, (x, 2.6), (x, 2.76))
        vec(ax, x, 2.76, h=0.3, fcs=(c2, c2, c3, c3))
    # nhánh slot
    for x in xs:
        arr(ax, (x, 3.06), (x, 3.3))
    rbox(ax, L, 3.3, R - L, 0.3)
    txt(ax, (L + R) / 2, 3.45, f"Linear {2 * f['H']} → {f['n_tag']}: điểm emission cho mỗi âm tiết")
    for x in xs:
        arr(ax, (x, 3.6), (x, 3.8))
    rbox(ax, L, 3.8, R - L, 0.6, fc=BAND, z=1)
    crf_chain(ax, xs, 3.98)
    txt(ax, (L + R) / 2, 4.26, f"CRF: điểm chuyển {f['n_tag']} × {f['n_tag']} + start/end · Viterbi khi dự đoán")
    for x in xs:
        arr(ax, (x, 4.4), (x, 4.56))
    iob_chips(ax, xs, f["tags"], 4.56, w=0.38)
    brackets(ax, xs, f["tags"], 4.96, half=0.19)
    txt(ax, L, 5.88, "Nhánh slot", size=8, weight="bold", ha="left")
    # nhánh intent
    arr(ax, (xs[-1] + 0.1, 2.91), (cL, 2.91))
    rbox(ax, cL, 2.68, cR - cL, 0.46)
    txt(ax, cx, 3.02, "Attention pooling", weight="bold")
    txt(ax, cx, 2.8, r"$\alpha_t = \mathrm{softmax}_t\,(v^{\top}\tanh(W h_t))$", size=7.2)
    arr(ax, (cx, 3.14), (cx, 3.28))
    from matplotlib.patches import Rectangle
    y_top, dy = 4.42, 0.145
    xb, bmax, amax = cL + 0.62, 1.0, max(f["alpha"])
    for i, (t, a) in enumerate(zip(ex["tokens"], f["alpha"])):
        y = y_top - i * dy
        txt(ax, xb - 0.06, y, t, size=7, ha="right")
        ax.add_patch(Rectangle((xb, y - 0.05), bmax * a / amax, 0.1, fc=COLOR["B1"], ec="none", zorder=4))
        txt(ax, xb + bmax * a / amax + 0.05, y, td.vn(a, 2) if a >= 0.005 else "<0,01", size=6.6, color=INK2,
            ha="left")
    rbox(ax, cL, 3.28, cR - cL, 1.27, fc="none", ec=GRID, lw=0.8, z=1)
    arr(ax, (cx, 4.55), (cx, 4.7))
    rbox(ax, cL, 4.7, cR - cL, 0.36)
    txt(ax, cx, 4.88, r"$c = \sum_t \alpha_t h_t$" + f"  →  Linear {2 * f['H']} → {f['n_int']}", size=7.2)
    arr(ax, (cx, 5.06), (cx, 5.22))
    rbox(ax, cL, 5.22, cR - cL, 0.5, ec=INK, lw=1.1)
    txt(ax, cx, 5.6, "Intent dự đoán", size=6.8, color=INK2)
    txt(ax, cx, 5.37, f["intent"], size=7.8, weight="bold")
    txt(ax, cL, 5.88, "Nhánh intent", size=8, weight="bold", ha="left")
    txt(ax, L, -0.17, "Thanh xanh: trọng số α thật của B1wd (seed 42) trên câu dev này. Nét đứt: phần tùy chọn "
        "(B1c, word dropout).", size=6.6, color=INK2, ha="left")
    txt(ax, L, -0.34, f"B1wd có {td.vn(p['total'] / 1e6, 2)}M tham số: embedding {td.vn(p['embedding'] / 1e6, 2)}M"
        f" · BiLSTM {td.vn(p['encoder'] / 1e6, 2)}M · attention + 2 head + CRF {td.vn(p['head_crf'] / 1e6, 2)}M.",
        size=6.6, color=INK2, ha="left")
    td.save(fig, out, "K2_b1_bilstm_attention_crf", fmts)
    plt.close(fig)


# ---------------------------------------------------------------- K3: B2/B3 encoder + subword đầu + CRF
def fig_k3(plt, ex, words, b2, b3, ceil, out, fmts):
    W, H = 7.0, 6.0
    fig, ax = canvas(plt, W, H, y0=-0.8)
    n = len(ex["tokens"])
    xs = [2.0 + 0.56 * i for i in range(n)]
    spans, pos = [], 0
    for w in words:
        spans.append(list(range(pos, pos + len(w))))
        pos += len(w)
    wx = [sum(xs[i] for i in s) / len(s) for s in spans]
    ww = [0.46 + 0.56 * (len(s) - 1) for s in spans]
    xS, xE = 0.8, 6.6                                   # <s>, </s>
    lL, lR = 0.1, 1.5                                   # cột trái: nhánh intent
    sL, sR = 1.68, 6.22                                 # khối slot
    # đầu vào + tách từ
    txt(ax, 1.62, 0.35, "Âm tiết", size=7, color=INK2, ha="right")
    for x, t in zip(xs, ex["tokens"]):
        chip(ax, x, 0.22, t, w=0.48)
    txt(ax, 1.62, 0.88, "B3: tách từ (underthesea)\nB2: giữ nguyên âm tiết", size=6.8, color=INK2, ha="right",
        linespacing=1.3)
    for s, x, w, wd in zip(spans, wx, ww, words):
        for i in s:
            arr(ax, (xs[i], 0.48), (x + (xs[i] - x) * 0.6, 0.75))
        chip(ax, x, 0.75, "_".join(wd), w=w, fc=tint(COLOR["B3"], 0.2))
    # subword
    for x in wx:
        arr(ax, (x - 0.08, 1.01), (x - 0.08, 1.28))
    chip(ax, xS, 1.28, "<s>", w=0.46)
    chip(ax, xE, 1.28, "</s>", w=0.46)
    for j, x in enumerate(wx):
        chip(ax, x - 0.08, 1.28, f"$s_{j + 1}$", w=0.28, size=7.5)
        chip(ax, x + 0.14, 1.28, "", w=0.12, ls=(0, (2, 1.5)), lw=0.6, ec=INK2)
    for x in [xS] + [x - 0.08 for x in wx] + [x + 0.14 for x in wx] + [xE]:
        arr(ax, (x, 1.54), (x, 1.76))
    # encoder
    stack(ax, lL, 1.76, 6.95 - lL - 0.06, 0.86)
    txt(ax, lL + 0.1, 2.46, f"Encoder Transformer {b2['layers']} lớp (vẽ 1) · d = {b2['d']} · FFN {vn_int(b2['ffn'])}"
        " · self-attention hai chiều trên cả chuỗi subword", ha="left", weight="bold", size=7.3)
    legend_item(ax, lL + 0.12, 2.17, COLOR["B2"],
                f"B2: XLM-R base, SentencePiece, vocab {vn_int(b2['vocab'])}, {td.vn(b2['params']['total'] / 1e6, 1)}M tham số")
    legend_item(ax, lL + 0.12, 1.95, COLOR["B3"],
                f"B3: PhoBERT base, BPE trên từ đã tách, vocab {vn_int(b3['vocab'])}, {td.vn(b3['params']['total'] / 1e6, 1)}M tham số")
    # hidden
    for x in [xS] + [x - 0.08 for x in wx]:
        arr(ax, (x, 2.62), (x, 2.8))
    chip(ax, xS, 2.8, r"$h_{\langle s\rangle}$", w=0.46, size=7.5)
    for j, x in enumerate(wx):
        chip(ax, x - 0.08, 2.8, f"$h_{j + 1}$", w=0.28, size=7.5)
        chip(ax, x + 0.14, 2.8, "", w=0.12, ls=(0, (2, 1.5)), lw=0.6, ec=GRID)
    chip(ax, xE, 2.8, "", w=0.46, ls=(0, (2, 1.5)), lw=0.6, ec=GRID)
    # nhánh intent (cột trái)
    cx = (lL + lR) / 2
    arr(ax, (xS, 3.06), (xS, 3.28))
    rbox(ax, lL, 3.28, lR - lL, 0.46)
    txt(ax, cx, 3.51, f"Pooler\nLinear {b2['d']}×{b2['d']} + tanh", size=7, linespacing=1.3)
    arr(ax, (cx, 3.74), (cx, 3.94))
    rbox(ax, lL, 3.94, lR - lL, 0.46)
    txt(ax, cx, 4.17, f"Dropout {td.vn(b2['dropout'], 1)}\nLinear {b2['d']} → {b2['n_int']}", size=7,
        linespacing=1.3)
    arr(ax, (cx, 4.4), (cx, 4.6))
    rbox(ax, lL, 4.6, lR - lL, 0.78, ec=INK, lw=1.1)
    txt(ax, cx, 5.24, "Intent dự đoán", size=6.8, color=INK2)
    txt(ax, cx, 4.94, wrap2(ex["intent"], 14), size=7.8, weight="bold", linespacing=1.15)
    txt(ax, lL, 5.86, "Nhánh intent", size=8, weight="bold", ha="left")
    # nhánh slot
    for x in wx:
        arr(ax, (x - 0.08, 3.06), (x - 0.08, 3.28))
    rbox(ax, sL, 3.28, sR - sL, 0.32)
    txt(ax, (sL + sR) / 2, 3.44, f"Chỉ lấy $h_j$ của subword đầu mỗi từ → Dropout {td.vn(b2['dropout'], 1)}"
        f" → Linear {b2['d']} → {b2['n_tag']}", size=7.2)
    for x in wx:
        arr(ax, (x, 3.6), (x, 3.8))
    rbox(ax, sL, 3.8, sR - sL, 0.6, fc=BAND, z=1)
    crf_chain(ax, wx, 3.98)
    txt(ax, (sL + sR) / 2, 4.26, f"CRF trên chuỗi từ ({b2['n_tag']} × {b2['n_tag']}) · Viterbi", size=7.3)
    wt = []
    for s in spans:
        wt.append(ex["tags"][s[0]])
    for x in wx:
        arr(ax, (x, 4.4), (x, 4.56))
    iob_chips(ax, wx, wt, 4.56, w=0.36)
    txt(ax, sR + 0.08, 4.69, "nhãn mức từ", size=6.8, color=INK2, ha="left")
    for s, x in zip(spans, wx):
        for i in s:
            arr(ax, (x, 4.82), (xs[i], 5.04))
    iob_chips(ax, xs, ex["tags"], 5.04, w=0.36)
    txt(ax, sR + 0.08, 5.17, "B3: trải về\nâm tiết", size=6.8, color=INK2, ha="left", linespacing=1.3)
    brackets(ax, xs, ex["tags"], 5.44, half=0.19)
    txt(ax, sL, 5.86, "Nhánh slot", size=8, weight="bold", ha="left")
    # chú thích
    notes = [
        "Tách từ trên hình là kết quả thật của underthesea cho câu dev này. $s_j$ = subword đầu của từ j; "
        "ô nét đứt = 0 hoặc nhiều subword sau.",
        "Ranh giới subword là sơ đồ, không phải đầu ra tokenizer. B2 không tách từ: mỗi âm tiết là một từ, "
        f"CRF chạy trên {n} vị trí thay vì {len(words)}.",
        f"Nhãn mức từ = nhãn âm tiết đầu. Khi ranh giới từ cắt ngang span ({ceil['conflict_sent']}/"
        f"{vn_int(ceil['n_sent'])} câu dev), B3 không biểu diễn được span gốc: trần Slot F1 dev "
        f"{td.vn(ceil['f1'], 1)}.",
        f"{ceil['fallback_sent']}/{vn_int(ceil['n_sent'])} câu dev bị underthesea tách lệch âm tiết "
        "(vd. “77%” → “77 %”): code giữ nguyên âm tiết cho cả câu, B3 nhận câu không tách từ.",
    ]
    for k, s in enumerate(notes):
        txt(ax, lL, -0.12 - 0.17 * k, s, size=6.6, color=INK2, ha="left")
    td.save(fig, out, "K3_b2_b3_transformer_crf", fmts)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/fig/arch")
    ap.add_argument("--fmt", default="png,svg")
    ap.add_argument("--example-id", default=EXAMPLE_ID)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    fmts = a.fmt.split(",")

    train = td.read_jsonl(ROOT / "data/processed/vnslu/train.jsonl")
    dev = td.read_jsonl(ROOT / "data/processed/vnslu/dev.jsonl")
    ex = next(r for r in dev if r["id"] == a.example_id)
    fams, _ = td.load_runs(warn=lambda *_: None)
    r1, r1c = run_dir(fams, "b1_bilstm_wd", a.seed), run_dir(fams, "b1c_bilstm_char_wd", a.seed)
    r2, r3 = run_dir(fams, "b2_xlmr", a.seed), run_dir(fams, "b3_phobert", a.seed)

    f1 = b1_facts(r1, train, ex)
    p1c = td.param_groups(td.torch_load(r1c["dir"] / "model.pt"))
    b2, b3 = enc_facts(r2), enc_facts(r3)
    pr2, pr3 = read_pred(r2["dir"], ex["id"]), read_pred(r3["dir"], ex["id"])
    pr1 = read_pred(r1["dir"], ex["id"])
    words, fb = segment(ex["tokens"])
    cx_row = next(r for r in dev if r["id"] == CONFLICT_ID)
    cx_words, _ = segment(cx_row["tokens"])
    cx_exp, pos = [], 0
    for w in cx_words:
        t0 = cx_row["tags"][pos]
        cx_exp += ["O"] * len(w) if t0 == "O" else [t0] + ["I-" + t0[2:]] * (len(w) - 1)
        pos += len(w)
    ceil = seg_ceiling(dev)

    # ---- kiểm tra: mọi số in trên hình phải tái tạo được
    checks = []

    def chk(name, got, want):
        checks.append((name, got, want, got == want))

    E, H, I, T, V = f1["emb"], f1["H"], f1["n_int"], f1["n_tag"], f1["vocab"]
    chk("B1wd: embedding = vocab × emb", f1["params"]["embedding"], V * E)
    chk("B1wd: BiLSTM = công thức LSTM 2 lớp 2 hướng", f1["params"]["encoder"], lstm_params(E, H, f1["layers"]))
    chk("B1wd: attention + 2 head + CRF = công thức", f1["params"]["head_crf"], head_params(2 * H, I, T, True))
    chk("B1c-wd: BiLSTM + char-CNN = công thức (char 50, 50 bộ lọc, k 3)", p1c["encoder"],
        lstm_params(E + 50, H, f1["layers"]) + f1["chars"] * 50 + (50 * 50 * 3 + 50))
    chk("B1wd: labels.json của run = Labels(train)", f1["labels_match"], True)
    chk("B1wd: forward lại câu ví dụ = pred_dev.jsonl (intent)", f1["intent"], pr1["pred_intent"])
    chk("B1wd: forward lại câu ví dụ = pred_dev.jsonl (tag)", f1["tags"], pr1["pred_tags"])
    chk("B1wd: Σ α_t = 1", round(f1["alpha_sum"], 4), 1.0)
    chk("B1wd: câu ví dụ không có âm tiết <unk>", f1["unk_ids"], 0)
    for nm, b, pr in (("B2", b2, pr2), ("B3", b3, pr3)):
        chk(f"{nm}: head + CRF = công thức", b["params"]["head_crf"], head_params(b["d"], b["n_int"], b["n_tag"], False))
        chk(f"{nm}: số intent / nhãn = B1", (b["n_int"], b["n_tag"]), (I, T))
        chk(f"{nm}: pred_dev câu ví dụ = gold", (pr["pred_intent"], pr["pred_tags"]), (ex["intent"], ex["tags"]))
    chk("B2/B3: cùng số lớp, d, FFN, số tham số encoder", (b2["layers"], b2["d"], b2["ffn"], b2["params"]["encoder"]),
        (b3["layers"], b3["d"], b3["ffn"], b3["params"]["encoder"]))
    chk("B3 dùng tách từ, B2 không", (b3["word_segment"], b2["word_segment"]), (True, False))
    for nm, b in (("B2", b2), ("B3", b3)):
        b["tf"] = tf_breakdown(b["vocab"], b["pos"], b["d"], b["ffn"], b["layers"])
        chk(f"{nm}: embedding = V·d + P·d + d + 2d", b["params"]["embedding"], b["tf"]["embedding"])
        chk(f"{nm}: encoder = 12 × (QKVO + FFN + 2 LN) + pooler", b["params"]["encoder"], b["tf"]["encoder"])
    chk("Câu ví dụ: underthesea không fallback", fb, False)
    chk("Câu cắt ngang span: có từ 'đóng_cửa', trải ngược làm mất span device",
        ("đóng_cửa" in ["_".join(w) for w in cx_words], "device" in [t[2:] for t in cx_exp]), (True, False))
    chk("B3: trần Slot F1 dev do tách từ (gd2_results)", round(ceil["f1"], 1), EXPECT["b3_ceiling_dev"])
    chk("B3: số câu dev fallback (= con số 137 của gd2_results)", ceil["fallback_sent"], EXPECT["b3_fallback_sent"])
    chk("B3: câu có span bị cắt ngang = câu mất span khi trải về âm tiết", ceil["conflict_sent"], ceil["lost_sent"])

    plt = td.setup_mpl()
    plt.rcParams.update({"svg.hashsalt": "p0a2", "axes.grid": False})
    c_b1, c_tf = r1["cfg"]["train"]["intent_loss_coef"], b2["c"]
    fig_k1(plt, ex, f1, c_b1, c_tf, out, fmts)
    fig_k2(plt, ex, f1, out, fmts)
    fig_k3(plt, ex, words, b2, b3, ceil, out, fmts)

    # ---- md
    bad = [c for c in checks if not c[3]]
    L = ["# Hình kiến trúc K1–K3 (P0-A2)", "",
         "Sinh bởi `scripts/arch_figures.py`. Không đọc file test. Hình ở `docs/fig/arch/`.", "",
         f"Câu ví dụ (dev, id `{ex['id']}`): “{' '.join(ex['tokens'])}”, intent “{ex['intent']}”.", "",
         "## Số liệu dùng trên hình [KC]", "",
         "| Mục | Giá trị | Nguồn |", "|---|---|---|",
         f"| B1wd: vocab âm tiết, emb, hidden/hướng, số lớp | {vn_int(V)}, {E}, {H}, {f1['layers']} | checkpoint + config seed {a.seed} |",
         f"| Số intent / số nhãn IOB2 | {I} / {T} | `Labels(train)` = `labels.json` |",
         f"| B1wd: α_t trên câu ví dụ | " + ", ".join(f"{t} {td.vn(x, 2) if x >= 0.005 else '<0,01'}" for t, x in zip(ex['tokens'], f1['alpha']))
         + " | forward thật, eval mode |",
         f"| B1wd: xác suất intent dự đoán | {td.vn(f1['intent_prob'], 3)} | như trên |",
         f"| B2: vocab, vị trí tối đa, số lớp, d, FFN | {vn_int(b2['vocab'])}, {b2['pos']}, {b2['layers']}, {b2['d']}, {vn_int(b2['ffn'])} | shape checkpoint |",
         f"| B3: vocab, vị trí tối đa, số lớp, d, FFN | {vn_int(b3['vocab'])}, {b3['pos']}, {b3['layers']}, {b3['d']}, {vn_int(b3['ffn'])} | shape checkpoint |",
         f"| Tham số B1wd / B1c-wd / B2 / B3 | {vn_int(f1['params']['total'])} / {vn_int(p1c['total'])} / "
         f"{vn_int(b2['params']['total'])} / {vn_int(b3['params']['total'])} | đếm trên checkpoint |",
         f"| Encoder Transformer, mỗi lớp: Q/K/V/O, FFN, 2 LayerNorm | {vn_int(b2['tf']['attention'])} + "
         f"{vn_int(b2['tf']['ffn'])} + {vn_int(b2['tf']['layernorm'])} = {vn_int(b2['tf']['layer'])} | công thức = checkpoint |",
         f"| 12 lớp + pooler | {vn_int(b2['tf']['layers'])} + {vn_int(b2['tf']['pooler'])} = {vn_int(b2['tf']['encoder'])} | như trên |",
         f"| Embedding B2 / B3 (riêng bảng token) | {vn_int(b2['tf']['embedding'])} ({vn_int(b2['tf']['token_emb'])}) / "
         f"{vn_int(b3['tf']['embedding'])} ({vn_int(b3['tf']['token_emb'])}) | như trên |",
         f"| Tỉ lệ embedding / tổng: B2 / B3 | {td.vn(100 * b2['params']['embedding'] / b2['params']['total'], 1)}% / "
         f"{td.vn(100 * b3['params']['embedding'] / b3['params']['total'], 1)}% | như trên |",
         f"| Tách từ câu ví dụ (underthesea) | {' / '.join('_'.join(w) for w in words)} | `underthesea` {__import__('underthesea').__version__} |",
         f"| Ví dụ span bị cắt ngang (id `{CONFLICT_ID}`) | {' / '.join('_'.join(w) for w in cx_words)}; gold "
         f"{' '.join(cx_row['tags'])}; sau khi qua mức từ: {' '.join(cx_exp)} | như trên |",
         f"| B3 trên dev: câu fallback (tách lệch âm tiết) | {ceil['fallback_sent']}/{vn_int(ceil['n_sent'])} | như trên |",
         f"| B3 trên dev: âm tiết / từ | {td.vn(ceil['syl_per_word'], 2)} | như trên |",
         f"| B3: trần Slot F1 dev do tách từ, số câu bị cắt ngang span | {td.vn(ceil['f1'], 1)}, {ceil['conflict_sent']} | như trên |",
         "", "**Đính chính `gd2_results.md` §7 mục 3:** trần 97,9 đúng, nhưng 137/1.415 là số câu *fallback* "
         f"(underthesea tách lệch âm tiết), không phải số câu bị cắt ngang span ({ceil['conflict_sent']}).",
         "", "Ranh giới subword trên K3 là **sơ đồ** (máy không có tokenizer XLM-R/PhoBERT); hình ghi rõ điều này.", "",
         "## Kiểm tra", "", "| Kiểm tra | Tính được | Mong đợi | Đạt |", "|---|---|---|---|"]
    for name, got, want, ok in checks:
        L.append(f"| {name} | {got} | {want} | {'✓' if ok else '✗'} |")
    L += ["", f"**{len(checks) - len(bad)}/{len(checks)} kiểm tra đạt.**", ""]
    (ROOT / "docs/arch_figures.md").write_text("\n".join(L), encoding="utf-8")
    for name, got, want, ok in checks:
        print(("OK  " if ok else "SAI ") + name, "" if ok else f"→ {got} ≠ {want}")
    print(f"{len(checks) - len(bad)}/{len(checks)} kiểm tra đạt; hình ở {out}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
