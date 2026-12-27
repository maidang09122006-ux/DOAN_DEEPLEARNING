"""Mô hình chưa khớp train, hay khớp rồi mà không tổng quát được? So điểm train và dev theo từng miền.

Cần checkpoint (model.pt) trong thư mục run. Chỉ đọc train và dev. Train được dự đoán ở chế độ eval
(không dropout, không word dropout), nên đây là điểm khớp train thật, không phải điểm lúc đang học.
Điểm dev lấy từ dự đoán đã lưu của run (pred_dev.jsonl).

Chạy:  python -I -X utf8 scripts/train_dev_gap.py [cfg ...]                     (BiLSTM, cả tập train)
       python -I -X utf8 scripts/train_dev_gap.py b2_xlmr --max_train 300     (XLM-R trên CPU: mẫu 300 câu train mỗi miền, khoảng 1 phút mỗi run)
"""
import argparse
import random
import statistics as st
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from ablation_analysis import SEEDS, run_dir  # noqa: E402
from eval_suite import load_predictor  # noqa: E402
from slu.data import load_dataset, read_jsonl  # noqa: E402
from slu.metrics import strict_spans, vnslu_domain  # noqa: E402


def by_domain(rows, tags, intents):
    out = {}
    for dom in ("smarthome", "assistant"):
        idx = [i for i, r in enumerate(rows) if vnslu_domain(r["intent"]) == dom]
        G, P = [set(strict_spans(rows[i]["tags"])) for i in idx], [set(strict_spans(tags[i])) for i in idx]
        tp, n = sum(len(g & p) for g, p in zip(G, P)), sum(len(g) + len(p) for g, p in zip(G, P))
        out[dom] = 200 * tp / n, 100 * sum(intents[i] == rows[i]["intent"] for i in idx) / len(idx), len(idx)
    return out


def saved_dev(d, dev):
    p = read_jsonl(d / "pred_dev.jsonl")
    assert [x["id"] for x in p] == [r["id"] for r in dev]
    return [x["pred_tags"] for x in p], [x["pred_intent"] for x in p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg", nargs="*", default=["b1_bilstm_wd", "abl_tf_lr0.0003_l2"])
    ap.add_argument("--max_train", type=int, default=0, help="số câu train lấy mẫu cho mỗi miền, 0 = lấy hết")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    ds = load_dataset("vnslu")
    train = ds["train"]
    if a.max_train:
        rng = random.Random(2024)
        train = [r for dom in ("smarthome", "assistant")
                 for r in rng.sample([x for x in ds["train"] if vnslu_domain(x["intent"]) == dom], a.max_train)]
    print("| Mô hình | miền | số câu train / dev | Slot F1 train | Slot F1 dev | Intent train | Intent dev |\n|---|---|---|---|---|---|---|")
    for cfg in a.cfg:
        res = []
        for s in SEEDS:
            d = run_dir(cfg, s)
            _, predict, _ = load_predictor(d, ds["train"])
            res.append({"train": by_domain(train, *predict(train)[:2]), "dev": by_domain(ds["dev"], *saved_dev(d, ds["dev"]))})
        for dom in ("smarthome", "assistant"):
            c = [f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" for v in ([r[sp][dom][k] for r in res] for k in (0, 1) for sp in ("train", "dev"))]
            print(f"| {cfg} | {dom} | {res[0]['train'][dom][2]} / {res[0]['dev'][dom][2]} | " + " | ".join(c) + " |", flush=True)


if __name__ == "__main__":
    main()
