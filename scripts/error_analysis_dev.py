"""Phân tích lỗi trên DEV (không đọc test): số liệu cho docs/phan_tich_loi_dev.md.

Chạy:  python -I -X utf8 scripts/error_analysis_dev.py [cfg ...]
Mặc định: p04_r4 (mô hình cuối) g4_b2_sub0.5_noise0.5 b2_xlmr b1_bilstm_wd

Đọc suite_preds/orig.jsonl của mọi seed của mỗi config (experiments/runs và experiments/kaggle/*/unz/runs).
In ra:
  - phân loại lỗi span, F1 khắt khe vs nới biên (đúng loại + chồng lấn), lỗi biên theo nhóm seen/partial/new,
    lệch biên đúng 1 token ở mép, F1 theo miền, loại slot yếu nhất, nhầm loại, nhầm intent,
    số span sai có loại slot chưa từng đi cùng intent dự đoán (trong train);
  - trần Slot F1 nếu sửa hết từng loại lỗi, và lỗi lệch 1 token có do quy ước gán nhãn không (train_edges);
  - quy ước gán nhãn của vài token đơn vị trên train/dev (không đếm test).
Span được duyệt theo thứ tự đã sắp xếp nên chạy lại luôn ra cùng một kết quả.
"""
import glob
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from slu.data import load_dataset, read_jsonl  # noqa: E402
from slu.metrics import build_value_index, strict_spans, value_group, vnslu_domain  # noqa: E402

BUOI = {"sáng", "chiều", "tối", "trưa", "đêm"}


def runs(cfg):
    ps = glob.glob("experiments/runs/*/") + glob.glob("experiments/kaggle/*/unz/runs/*/")
    return sorted(p for p in ps if re.sub(r"_s\d+.*$", "", Path(p).name) == cfg
                  and (Path(p) / "suite_preds" / "orig.jsonl").exists())      # bỏ thư mục chỉ có dự đoán test


def f1(tp, npred, ngold):
    return 2 * tp / (npred + ngold) if npred + ngold else 0.0


def train_edges(train):
    """Đếm ở train: (loại slot, mép trái/phải, token) nằm TRONG hay NGAY NGOÀI mép của span loại đó."""
    inn, out = Counter(), Counter()
    for r in train:
        t = r["tokens"]
        for ty, a, b in strict_spans(r["tags"]):
            if b - a > 1:                              # span 1 token: token đó là cả span, không phải mép
                inn[(ty, "L", t[a])] += 1
                inn[(ty, "R", t[b - 1])] += 1
            if a:
                out[(ty, "L", t[a - 1])] += 1
            if b < len(t):
                out[(ty, "R", t[b])] += 1
    return inn, out


def edge_cause(x, y, gold_in, thr):
    """x, y = số lần ở train token đó nằm trong / ngoài mép; gold_in = gold dev để token đó trong span."""
    if x + y == 0:
        return "train chưa có"
    if min(x, y) / (x + y) >= thr:
        return "train lẫn lộn"
    return "gold dev ngược với train" if (x > y) != gold_in else "train rõ, mô hình sai"


def analyze(cfg, gold, vidx, comp, edges):
    R = runs(cfg)
    if not R:
        print(f"\n!! không tìm thấy run cho {cfg}")
        return
    k = len(R)
    cat, grp, grp_err, bgrp = Counter(), Counter(), Counter(), Counter()
    per_t = defaultdict(Counter)
    conf_type, intent_conf, edge_tok = Counter(), Counter(), Counter()
    dom = defaultdict(lambda: [0, 0, 0])
    strict, relax, incompat = [], [], []
    n_int = n_int_err = edge_tot = edge_one = 0
    shifts, ceil = [], []
    for rd in R:
        tp = tpr = npred = ngold = wrong = bad = 0
        fix = Counter()
        for p in read_jsonl(Path(rd) / "suite_preds" / "orig.jsonl"):
            g = gold[p["id"]]
            toks = g["tokens"]
            G = set(strict_spans(g["tags"]))
            P = set(strict_spans(p["pred_tags"]))
            Gs, Ps = sorted(G), sorted(P)
            tp += len(G & P)
            npred += len(P)
            ngold += len(G)
            used = set()  # F1 nới biên: ghép 1-1 tham lam span gold với span dự đoán cùng loại, có chồng lấn
            for (t, a, b) in Gs:
                for q in Ps:
                    if q not in used and q[0] == t and q[1] < b and a < q[2]:
                        used.add(q)
                        tpr += 1
                        break
            d = dom[vnslu_domain(g["intent"])]
            d[0] += len(G & P)
            d[1] += len(P)
            d[2] += len(G)
            n_int += 1
            if p["pred_intent"] != g["intent"]:
                n_int_err += 1
                intent_conf[(g["intent"], p["pred_intent"])] += 1
            for (t, a, b) in Gs:
                gr = value_group(vidx, t, toks[a:b])
                grp[gr] += 1
                per_t[t]["gold"] += 1
                if (t, a, b) in P:
                    cat["đúng"] += 1
                    per_t[t]["tp"] += 1
                    continue
                grp_err[gr] += 1
                ov = [q for q in Ps if q[1] < b and a < q[2]]
                same = [q for q in ov if q[1] == a and q[2] == b]
                if same:
                    cat["đúng biên, sai loại"] += 1
                    fix["đúng biên, sai loại"] += 1
                    conf_type[(t, same[0][0])] += 1
                elif any(q[0] == t for q in ov):
                    cat["đúng loại, sai biên"] += 1
                    fix["đúng loại, sai biên"] += 1
                    if any(q[0] == t and abs(q[1] - a) + abs(q[2] - b) == 1 for q in ov):
                        fix["lệch 1 token"] += 1
                    bgrp[gr] += 1
                elif ov:
                    cat["sai cả biên lẫn loại"] += 1
                else:
                    cat["bỏ sót hoàn toàn"] += 1
                for q in ov:  # lệch biên cùng loại: có phải chỉ lệch đúng 1 token ở mép?
                    if q[0] == t:
                        edge_tot += 1
                        diff = set(range(a, b)) ^ set(range(q[1], q[2]))
                        if len(diff) == 1:
                            edge_one += 1
                            i = diff.pop()
                            edge_tok[toks[i]] += 1
                            k3 = (t, "L" if q[1] != a else "R", toks[i])
                            shifts.append((edges[0][k3], edges[1][k3], a <= i < b))
            for q in Ps:
                per_t[q[0]]["pred"] += 1
                if not any(a2 < q[2] and q[1] < b2 for (_, a2, b2) in G):
                    cat["thừa (span không có thật)"] += 1
                if q not in G:
                    wrong += 1
                    if q[0] not in comp[p["pred_intent"]]:
                        bad += 1
        strict.append(f1(tp, npred, ngold))
        ceil.append({c: f1(tp + v, npred, ngold) for c, v in fix.items()})
        relax.append(f1(tpr, npred, ngold))
        incompat.append(f"{Path(rd).name.split('_s4')[-1][:1] and 's4' + Path(rd).name.split('_s4')[-1][:1]}: {bad}/{wrong}")

    tot = sum(c["gold"] for c in per_t.values())
    print(f"\n######## {cfg}  ({k} seed, dev orig, cộng dồn qua seed)")
    print(f"Slot F1 khắt khe = {100 * sum(strict) / k:.2f} | nới biên = {100 * sum(relax) / k:.2f} | "
          f"chênh = {100 * (sum(relax) - sum(strict)) / k:.2f}")
    print(f"Phân loại lỗi (% trên {tot} span gold):")
    for c, v in cat.most_common():
        print(f"   {c:28s} {v:6d} ({100 * v / tot:5.1f}%)")
    print("Tỉ lệ lỗi theo nhóm giá trị:", {g: f"{100 * grp_err[g] / grp[g]:.1f}% của {grp[g] // k}/seed" for g in grp})
    print("Lỗi 'đúng loại, sai biên' theo nhóm:", {g: f"{100 * bgrp[g] / grp[g]:.1f}%" for g in grp})
    print(f"Lệch biên cùng loại: {edge_tot}; lệch đúng 1 token ở mép: {edge_one} "
          f"({100 * edge_one / max(edge_tot, 1):.0f}%); token: {edge_tok.most_common(12)}")
    for thr in (0.05, 0.1, 0.2):
        c = Counter(edge_cause(*s, thr) for s in shifts)
        print(f"   nguyên nhân lệch 1 token (coi train là lẫn lộn khi thiểu số ≥ {thr:.0%}):",
              {n: f"{v} ({100 * v / len(shifts):.0f}%)" for n, v in c.most_common()})
    print("Trần Slot F1 nếu sửa hết loại lỗi:", {c: f"{100 * sum(x[c] for x in ceil) / k:.2f}" for c in sorted(ceil[0])})
    print("F1 theo miền:", {m: f"{100 * f1(*v):.1f} (gold/seed={v[2] // k})" for m, v in dom.items()})
    rows = sorted((f1(c["tp"], c["pred"], c["gold"]), t, c["gold"] // k, c["gold"] - c["tp"]) for t, c in per_t.items())
    print("10 loại slot F1 thấp nhất (F1, loại, gold/seed, miss cộng dồn):")
    for f, t, n, e in rows[:10]:
        print(f"   {100 * f:5.1f}  {t:22s} n={n:4d} miss={e}")
    print("Nhầm loại (gold -> pred):", conf_type.most_common(8))
    print(f"Intent sai: {n_int_err}/{n_int}; cặp nhầm:", intent_conf.most_common(6))
    print("Span sai có loại chưa từng đi cùng intent dự đoán (train), theo seed (sai_loại/tổng_span_sai):", incompat)


def conventions(d):
    print("\n######## Quy ước gán nhãn (chỉ train/dev)")
    for sp in ("train", "dev"):
        S = defaultdict(Counter)
        for r in d[sp]:
            t = r["tokens"]
            for ty, a, b in strict_spans(r["tags"]):
                v, nxt = t[a:b], (t[b] if b < len(t) else "")
                if ty in ("number_of_passengers", "number_of_servings"):
                    S[ty]["trong span" if "người" in v else ("ngay sau span" if nxt == "người" else "không có")] += 1
                elif ty == "rating":
                    S[ty]["trong span" if "sao" in v else ("ngay sau span" if nxt == "sao" else "không có")] += 1
                elif ty == "time_at":
                    S["time_at 'X giờ <buổi>'"]["buổi trong span"] += sum(
                        1 for i in range(a, b - 1) if t[i] == "giờ" and t[i + 1] in BUOI)
                    if t[b - 1] == "giờ" and nxt in BUOI:
                        S["time_at 'X giờ <buổi>'"]["buổi ngoài span"] += 1
        print(f"  {sp}:", {key: dict(c) for key, c in S.items()})


def main():
    cfgs = sys.argv[1:] or ["p04_r4", "g4_b2_sub0.5_noise0.5", "b2_xlmr", "b1_bilstm_wd"]
    d = load_dataset("vnslu")
    vidx = build_value_index(d["train"])
    comp = defaultdict(set)  # intent -> các loại slot từng xuất hiện cùng nó trong train
    for r in d["train"]:
        for t, _, _ in strict_spans(r["tags"]):
            comp[r["intent"]].add(t)
    gold = {r["id"]: r for r in read_jsonl("data/processed/vnslu/eval_sets/dev/orig.jsonl")}
    edges = train_edges(d["train"])
    for c in cfgs:
        analyze(c, gold, vidx, comp, edges)
    conventions(d)


if __name__ == "__main__":
    main()
