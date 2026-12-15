"""GĐ3: nạp mô hình đã lưu của một run, chấm trên mọi tập trong eval_sets/dev, ghi suite.json.

Chạy:  python -I -X utf8 scripts/eval_suite.py --run experiments/runs/<run_id> [--threads 8]
       B0 (classic, không lưu mô hình): --run trỏ tới run B0; mô hình được HUẤN LUYỆN LẠI (tất định).
Output trong run_dir:
  suite.json                 metric mỗi tập (+ recall trên span bị thay/che, + recall của chính các span đó ở câu gốc)
  suite_preds/<tập>.jsonl    dự đoán mỗi câu (cho bootstrap)
Kiểm tra an toàn: Slot F1 trên tập 'orig' phải khớp metrics.json['dev'] của run (sai lệch -> báo lỗi).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slu.counterfactual import cf_recall  # noqa: E402
from slu.data import Labels, load_dataset, read_jsonl  # noqa: E402
from slu.metrics import build_value_index, evaluate, strict_spans, vnslu_domain  # noqa: E402
from train import build_neural, predict_neural, write_preds  # noqa: E402

SETS_ROOT = ROOT / "data" / "processed" / "vnslu" / "eval_sets"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_predictor(run_dir, train):
    cfg = yaml.safe_load(open(run_dir / "config.yaml", encoding="utf-8"))
    labels = Labels(train)
    saved = json.loads((run_dir / "labels.json").read_text(encoding="utf-8"))
    assert saved == labels.to_dict(), "labels.json khác bảng nhãn dựng lại từ train"
    if cfg["model"]["type"] == "classic":
        from slu.models.classic import ClassicJoint
        m = ClassicJoint(cfg, cfg.get("_seed", 42))
        m.fit(train)
        return cfg, m.predict, None
    model = build_neural(cfg, labels, train)
    sd = torch.load(run_dir / "model.pt", map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    model.to(DEVICE).eval()
    bs = cfg["train"].get("eval_batch_size", 64)
    return cfg, (lambda rows: predict_neural(model, model.featurize(rows), labels, bs, DEVICE)), model


def recall_on(rows, preds, key):
    hit = tot = 0
    for r, p in zip(rows, preds):
        ps = set(strict_spans(p))
        for t, a, b in r.get(key, []):
            tot += 1
            hit += (t, a, b) in ps
    return hit / tot if tot else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--split", default="dev", choices=["dev", "test", "dev_norm", "test_norm"],
                    help="test*: CHỈ lưu dự đoán, không tính metric (test discipline). *_norm: tập đã qua "
                         "normalize_baseline.py (restore-then-parse); ghi suite_dev_norm.json")
    ap.add_argument("--only", default=None,
                    help="chỉ chấm các tập có tên bắt đầu bằng tiền tố này (+ orig); ghi suite<sfx>_<only>.json")
    args = ap.parse_args()
    ONLY = tuple(args.only.split(",")) if args.only else None      # nhiều tiền tố, ngăn bằng dấu phẩy
    SETS = SETS_ROOT / args.split
    torch.set_num_threads(args.threads)
    run_dir = Path(args.run)
    d = load_dataset("vnslu")
    train, dev = d["train"], d["dev"]
    vidx = build_value_index(train)
    t0 = time.time()
    cfg, predict, model = load_predictor(run_dir, train)
    sfx = "" if args.split == "dev" else "_" + args.split
    if args.split.startswith("test"):
        (run_dir / f"suite_preds{sfx}").mkdir(exist_ok=True)
        for p in sorted(SETS.glob("*.jsonl")):
            if ONLY and not p.stem.startswith(ONLY):
                continue
            rows = read_jsonl(p)
            tags, ints = predict(rows)
            write_preds(run_dir / f"suite_preds{sfx}" / p.name, rows, tags, ints)
            print("saved test preds", p.stem, flush=True)
        return
    dev_tok = {r["id"]: r["tokens"] for r in dev}
    (run_dir / f"suite_preds{sfx}").mkdir(exist_ok=True)
    res, orig_pred = {}, None
    names = ["orig"] + sorted(p.stem for p in SETS.glob("*.jsonl") if p.stem != "orig"
                              and (not ONLY or p.stem.startswith(ONLY)))
    for name in names:
        rows = read_jsonl(SETS / f"{name}.jsonl")
        tags, ints = predict(rows)
        write_preds(run_dir / f"suite_preds{sfx}" / f"{name}.jsonl", rows, tags, ints)
        is_cf = name.startswith(("swap", "mask"))
        kw = {"domain_fn": vnslu_domain}
        if name != "mask":
            kw["value_index"] = vidx
            if not is_cf:                                   # nhiễu: nhóm tính trên token SẠCH
                kw["group_tokens"] = [dev_tok[r["id"]] for r in rows]
        m = evaluate(rows, tags, ints, **kw)
        if name == "orig" and args.split == "dev":
            orig_pred = {r["id"]: (t, i) for r, t, i in zip(rows, tags, ints)}
            ref = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["dev"]["slot_f1"]
            m["check_vs_metrics_json"] = m["slot_f1"] - ref
            if abs(m["slot_f1"] - ref) > 0.002:
                raise SystemExit(f"Slot F1 orig {m['slot_f1']:.4f} khác metrics.json {ref:.4f}: nạp mô hình sai?")
        if is_cf:
            m["cf_recall"], m["cf_n"] = cf_recall(rows, tags)
            # cùng các span đó ở câu gốc (để so trước/sau trên đúng một tập span)
            m["cf_orig_recall"] = recall_on(rows, [orig_pred[r["orig_id"]][0] for r in rows], "cf_orig_spans")
            m["intent_acc_orig_subset"] = sum(orig_pred[r["orig_id"]][1] == r["intent"] for r in rows) / len(rows)
        res[name] = m
        print(f"{name:12s} n={m['n']:5d} intent {m['intent_acc']:.4f} slotF1 {m['slot_f1']:.4f}"
              + (f" cf_recall {m['cf_recall']:.4f} (orig {m['cf_orig_recall']:.4f})" if is_cf else ""), flush=True)
    seg = getattr(model, "seg_stats", None)
    out = {"run": run_dir.name, "sec": round(time.time() - t0, 1), "seg_stats": seg, "sets": res}
    (run_dir / f"suite{sfx}{'_' + args.only.replace(',', '+') if args.only else ''}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done", run_dir.name, f"{out['sec']/60:.1f} min")


if __name__ == "__main__":
    main()
