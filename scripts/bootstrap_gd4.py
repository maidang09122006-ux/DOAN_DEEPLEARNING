"""GĐ4 §6: paired bootstrap theo câu dev (10.000 lần) cho các so sánh CHÍNH, có hiệu chỉnh Holm trên họ so sánh chính.

Khác bootstrap.py (GĐ3): (1) tên cấu hình GĐ4; (2) có chế độ "norm" (dự đoán của câu đã qua restore-then-parse,
đọc từ suite_preds_dev_norm/); (3) thêm chỉ số cf_ln = recall span bị thay đã CHUẨN HÓA THEO ĐỘ DÀI (trọng số = phân bố
độ dài của swap_seen, như scripts/swap_lennorm.py), đúng chỉ số chọn/ngưỡng A ở gd4_spec §3.3 và §6.

Họ so sánh chính (Holm, alpha = 0,05, một phía theo hướng giả thuyết "cải thiện"): các dòng có held="H1" trong PRIMARY.
Các dòng held="drop" là kiểm tra câu sạch không giảm quá 1 điểm: báo KTC, KHÔNG đưa vào Holm.

Chạy:  python -I -X utf8 scripts/bootstrap_gd4.py   -> docs/gd4_bootstrap.json, docs/gd4_bootstrap_table.md
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.data import read_jsonl  # noqa: E402
from slu.metrics import strict_spans  # noqa: E402

SPLIT = "test" if len(sys.argv) > 1 and sys.argv[1] == "test" else "dev"   # test: chỉ phân tích dự đoán đã chấm ở score_gd4_test.py
SETS = ROOT / f"data/processed/vnslu/eval_sets/{SPLIT}"
SUB_RAW = "suite_preds" if SPLIT == "dev" else "suite_preds_test"
SUB_NORM = "suite_preds_dev_norm" if SPLIT == "dev" else "suite_preds_test_norm"
B, SEED, ALPHA = 10_000, 2024, 0.05
BK = 4  # bucket độ dài 1,2,3,>=4


def run_dirs(cfg, mode):
    sub = SUB_RAW if mode == "raw" else SUB_NORM
    ps = glob.glob(str(ROOT / "experiments/runs/*/")) + glob.glob(str(ROOT / "experiments/kaggle/*/unz/runs/*/"))
    return sorted(p for p in ps if re.sub(r"_s\d+.*$", "", Path(p.rstrip("/\\")).name) == cfg and (Path(p) / sub).exists())


def _lenw():
    rows = read_jsonl(SETS / "swap_seen.jsonl")
    c = np.zeros(BK)
    for r in rows:
        for t, a, b in r["cf_spans"]:
            c[min(b - a, BK) - 1] += 1
    return c / c.sum()


W = _lenw()


def sent_stats(run, set_name, metric, mode):
    sub = SUB_RAW if mode == "raw" else SUB_NORM
    rows = read_jsonl(SETS / f"{set_name}.jsonl")
    preds = {p["id"]: p for p in read_jsonl(Path(run) / sub / f"{set_name}.jsonl")}
    out = {}
    for r in rows:
        p = preds[r["id"]]
        key = r.get("orig_id", r["id"])
        q = set(strict_spans(p["pred_tags"]))
        if metric == "slot_f1":
            g = set(strict_spans(r["tags"]))
            out[key] = (len(g & q), len(q), len(g))
        else:  # cf_ln: (hit, tot) cho từng bucket độ dài
            v = np.zeros(2 * BK)
            for t, a, b in r["cf_spans"]:
                k = min(b - a, BK) - 1
                v[2 * k + 1] += 1
                v[2 * k] += (t, a, b) in q
            out[key] = tuple(v)
    return out


def score(arr, metric):
    if metric == "slot_f1":
        return 2 * arr[..., 0] / np.maximum(arr[..., 1] + arr[..., 2], 1)
    hit, tot = arr[..., 0::2], arr[..., 1::2]
    return (W * hit / np.maximum(tot, 1)).sum(-1)


def compare(a_spec, b_spec, metric):
    (ca, sa_, ma), (cb, sb_, mb) = a_spec, b_spec
    A = [sent_stats(r, sa_, metric, ma) for r in run_dirs(ca, ma)]
    Bs = [sent_stats(r, sb_, metric, mb) for r in run_dirs(cb, mb)]
    if not A or not Bs:
        return None
    keys = sorted(set.intersection(*[set(x) for x in A + Bs]))
    a = np.array([[x[k] for k in keys] for x in A], float)
    b = np.array([[x[k] for k in keys] for x in Bs], float)
    obs = score(a.sum(1), metric).mean() - score(b.sum(1), metric).mean()
    rng = np.random.default_rng(SEED)
    n, diffs = len(keys), []
    for _ in range(B // 500):
        idx = rng.integers(0, n, size=(500, n))
        cnt = np.zeros((500, n))
        np.add.at(cnt, (np.arange(500)[:, None], idx), 1)
        da = score(np.einsum("bn,snk->sbk", cnt, a), metric)
        db = score(np.einsum("bn,snk->sbk", cnt, b), metric)
        diffs.append(da.mean(0) - db.mean(0))
    diffs = np.concatenate(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = float(max((diffs <= 0).mean() if obs > 0 else (diffs >= 0).mean(), 1 / B))
    return {"A": list(a_spec), "B": list(b_spec), "metric": metric, "n_sent": n, "seeds": [len(A), len(Bs)],
            "diff": float(obs), "ci95": [float(lo), float(hi)], "p_one_sided": p}


def R(cfg, s, m="raw"):
    return (cfg, s, m)


# (A, B, metric, họ, mô tả tiêu chí).  hiệu = A - B.
PRIMARY = [
    (R("g4_b2_noise_q0.5", "mixed_0.3"), R("b2_xlmr", "mixed_0.3"), "slot_f1", "H1", "B: B2+B > B2, trộn 30%"),
    (R("g4_b2_noise_q0.5", "vilex_3x"), R("b2_xlmr", "vilex_3x"), "slot_f1", "H1", "B: nhiễu thật 3x, B2+B > B2"),
    (R("g4_b2_noise_q0.5", "vilex_3x"), R("b2_xlmr", "vilex_3x", "norm"), "slot_f1", "H1", "B: B2+B > B2 sửa-trước, nhiễu thật 3x"),
    (R("g4_b2_sub_p0.5", "swap_unseen"), R("b2_xlmr", "swap_unseen"), "cf_ln", "H1", "A: B2+A > B2, swap-unseen chuẩn hóa độ dài"),
    (R("g4_b2_sub0.5_noise0.5", "swap_unseen"), R("g4_b2_noise_q0.5", "swap_unseen"), "cf_ln", "H1", "A+B > B, swap-unseen (đóng góp của A)"),
    (R("g4_b2_sub0.5_noise0.5", "mixed_0.3"), R("g4_b2_sub_p0.5", "mixed_0.3"), "slot_f1", "H1", "A+B > A, trộn 30% (đóng góp của B)"),
    (R("g4_b3_noise_q0.5", "mixed_0.3"), R("b3_phobert", "mixed_0.3"), "slot_f1", "H1", "B3+B > B3, trộn 30%"),
    (R("g4_b1wd_noise_q0.5", "mixed_0.3"), R("b1_bilstm_wd", "mixed_0.3"), "slot_f1", "H1", "B1wd+B > B1wd, trộn 30%"),
    (R("g4_b1wd_noise_q0.5", "vilex_3x"), R("b1_bilstm_wd", "vilex_3x", "norm"), "slot_f1", "H1", "B1wd+B > B1wd sửa-trước, nhiễu thật 3x"),
]
DROP = [  # câu sạch: báo hiệu và KTC; tiêu chí là cận dưới KTC > -1 điểm
    (R("g4_b2_noise_q0.5", "orig"), R("b2_xlmr", "orig"), "slot_f1", "drop", "B2+B so với B2, câu sạch"),
    (R("g4_b2_sub_p0.5", "orig"), R("b2_xlmr", "orig"), "slot_f1", "drop", "B2+A so với B2, câu sạch"),
    (R("g4_b2_sub0.5_noise0.5", "orig"), R("b2_xlmr", "orig"), "slot_f1", "drop", "B2+A+B so với B2, câu sạch"),
    (R("g4_b3_noise_q0.5", "orig"), R("b3_phobert", "orig"), "slot_f1", "drop", "B3+B so với B3, câu sạch"),
    (R("g4_b1wd_noise_q0.5", "orig"), R("b1_bilstm_wd", "orig"), "slot_f1", "drop", "B1wd+B so với B1wd, câu sạch"),
]


def holm(res):
    idx = sorted(range(len(res)), key=lambda i: res[i]["p_one_sided"])
    m, stop = len(res), False
    for rank, i in enumerate(idx):
        thr = ALPHA / (m - rank)
        res[i]["holm_threshold"] = thr
        if stop or res[i]["p_one_sided"] > thr:
            stop = True
        res[i]["holm_reject"] = not stop


if __name__ == "__main__":
    out, rows = [], []
    for spec in PRIMARY + DROP:
        r = compare(*spec[:3])
        if r is None:
            print("BỎ QUA (thiếu run):", spec[4]); continue
        r["family"], r["label"] = spec[3], spec[4]
        out.append(r)
    prim = [r for r in out if r["family"] == "H1"]
    holm(prim)
    lines = ["| So sánh | metric | seed (A/B) | hiệu (A−B) | KTC 95% | p | ngưỡng Holm | kết luận |", "|---|---|---|---|---|---|---|---|"]
    for r in prim:
        lines.append(f"| {r['label']} | {r['metric']} | {r['seeds'][0]}/{r['seeds'][1]} | {100*r['diff']:+.2f} | "
                     f"[{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}] | {r['p_one_sided']:.4f} | {r['holm_threshold']:.4f} | "
                     f"{'bác bỏ H0' if r['holm_reject'] else 'không bác bỏ'} |")
    lines += ["", "Câu sạch (tiêu chí: cận dưới KTC 95% > −1 điểm):", "",
              "| So sánh | seed (A/B) | hiệu (A−B) | KTC 95% | đạt tiêu chí |", "|---|---|---|---|---|"]
    for r in out:
        if r["family"] == "drop":
            lines.append(f"| {r['label']} | {r['seeds'][0]}/{r['seeds'][1]} | {100*r['diff']:+.2f} | "
                         f"[{100*r['ci95'][0]:+.2f}, {100*r['ci95'][1]:+.2f}] | {'đạt' if 100*r['ci95'][0] > -1 else 'KHÔNG'} |")
    (ROOT / f"docs/gd4_bootstrap{'' if SPLIT == 'dev' else '_test'}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / f"docs/gd4_bootstrap{'' if SPLIT == 'dev' else '_test'}_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
