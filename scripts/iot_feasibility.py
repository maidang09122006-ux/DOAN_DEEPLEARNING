"""Đo tính khả thi khi đưa mô hình vào hệ thống nhà thông minh (IoT). Chỉ dùng train và dev, không huấn luyện thêm.

Chạy lần lượt (cần dữ liệu và trọng số trên máy, hai thứ này không có trong repo):
  python -X utf8 scripts/iot_feasibility.py export  --run <run> --variant trim-int8               nén, lưu thành một file
  python -X utf8 scripts/iot_feasibility.py predict --run <run> --variant trim-int8               dự đoán dev kèm độ tin cậy
  python -X utf8 scripts/iot_feasibility.py cost    --run <run> --variant trim-int8 --threads 1 --core 14   kích thước, RAM, độ trễ
  python -X utf8 scripts/iot_feasibility.py report                                                -> docs/iot_results.json
  python -X utf8 scripts/iot_feasibility.py demo    --text "tat quat tran phong ngu sau 30 phut"  thử một câu bất kỳ

CPU đời mới có hai loại nhân nên độ trễ phụ thuộc nhân mà hệ điều hành chọn. Số trong docs/ được đo riêng trên từng loại:
trên i7-13700H, --core 2 là một nhân hiệu năng, --core 14 là một nhân tiết kiệm điện; mỗi hệ đo hai lượt rồi lấy trung bình.

Hai cách nén, đều không cần huấn luyện lại:
  int8  lượng tử hóa động các lớp Linear và LSTM sang số nguyên 8 bit (trừ KEEP_FP32)
  trim  bảng embedding của XLM-R chỉ giữ các subword mà câu lệnh tiếng Việt cần; subword bị bỏ được tách nhỏ tiếp
"""
import argparse
import gc
import json
import re
import statistics as st
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psutil
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from slu.command import decode_with_confidence, slug, to_command, to_mqtt  # noqa: E402
from slu.data import read_jsonl, strip_diacritics_token  # noqa: E402
from slu.metrics import evaluate, strict_spans, vnslu_domain  # noqa: E402
from slu.noise import ABBREV, to_telex  # noqa: E402

warnings.filterwarnings("ignore", message=".*(quantiz|TypedStorage).*")
DATA = ROOT / "data" / "processed" / "vnslu"
CACHE = DATA / "iot"                                    # dự đoán từng câu: chỉ để trên máy, git bỏ qua
SETS = ["orig", "mixed_0.3", "vilex_3x"]
DEMO = CACHE / "model_g4_b2_sub0.5_noise0.5_trim-int8_s42.pt"     # bản nén, dùng cho demo khi không ghi --run
# Lớp Linear thứ hai của mỗi FFN trong XLM-R nhận đầu ra của GELU và không chịu được 8 bit nên giữ nguyên fp32.
# Biến thể trim-int8-all đổi cả lớp này, chỉ để đo xem mất bao nhiêu.
KEEP_FP32 = re.compile(r"layer\.\d+\.output\.dense$")


# ---------- nén ----------
def vietnamese_subwords(tok, train):
    """Subword cần giữ. Chỉ nhìn train và từ điển tiếng Việt của underthesea, không nhìn dev/test."""
    import underthesea
    words = {t for r in train for t in r["tokens"]}
    book = Path(underthesea.__file__).parent / "corpus" / "data" / "Viet74K.txt"
    words |= set(re.findall(r"\w+", book.read_text(encoding="utf-8").lower()))
    words |= {strip_diacritics_token(w) for w in words} | {to_telex(w) for w in words} | set(ABBREV.values())
    keep = {i for ids in tok(sorted(words), add_special_tokens=False)["input_ids"] for i in ids}
    chars = {c for w in words for c in w} | set(".,?!:/-")      # đủ ký tự đơn thì từ lạ nào cũng tách được
    return keep | {i for p, i in tok.get_vocab().items() if p.lstrip("▁") in chars}


def trim_vocab(model, keep):
    """Cắt từ điển và bảng embedding của XLM-R theo `keep`. Từ có đủ subword trong `keep` cho kết quả y như cũ."""
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
    spec = json.loads(model.tok.backend_tokenizer.to_str())
    special = [0, 1, 2, 3]                                      # <s> <pad> </s> <unk> giữ nguyên id
    ids = special + sorted(set(keep) - set(special))
    spec["model"]["vocab"] = [spec["model"]["vocab"][i] for i in ids]
    spec["added_tokens"] = [t for t in spec["added_tokens"] if t["id"] in special]
    model.tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(spec)), cls_token="<s>",
                                        pad_token="<pad>", sep_token="</s>", unk_token="<unk>")
    old = model.enc.embeddings.word_embeddings
    model.enc.embeddings.word_embeddings = nn.Embedding.from_pretrained(old.weight[ids].clone(), padding_idx=1)
    model._cache = {}
    return len(ids)


def packed(run, variant):
    fam, seed = name_of(run)
    return CACHE / f"model_{fam}_{variant}_s{seed}.pt"


def step_export(args):
    """Nén rồi lưu nguyên mô hình thành một file. Các bước sau nạp thẳng file này, đúng như khi triển khai."""
    from eval_suite import load_predictor
    CACHE.mkdir(exist_ok=True)
    train = read_jsonl(DATA / "train.jsonl")
    _, _, model = load_predictor(Path(args.run), train)
    if args.variant.startswith("trim"):
        print("subword giữ lại:", trim_vocab(model, vietnamese_subwords(model.tok, train)))
    if "int8" in args.variant:
        from torch.ao.quantization import quantize_dynamic
        names = {n for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.LSTM))
                 and (args.variant.endswith("-all") or not KEEP_FP32.search(n))}
        model = quantize_dynamic(model, names, dtype=torch.qint8, inplace=True)
    for p in model.parameters():
        p.requires_grad_(False)
    torch.save(model.eval(), packed(args.run, args.variant))
    print(packed(args.run, args.variant).name, round(packed(args.run, args.variant).stat().st_size / 1e6, 1), "MB")


def load(args):
    torch.set_num_threads(args.threads)
    return torch.load(packed(args.run, args.variant) if args.run else DEMO, weights_only=False)


@torch.no_grad()
def understand(model, rows, bs=64):
    """Câu -> [(nhãn, intent, độ tin cậy)], gồm cả bước tách subword và Viterbi. Gom câu cùng độ dài để đỡ đệm thừa."""
    out = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["tokens"]))
    for k in range(0, len(order), bs):
        part = order[k:k + bs]
        feats = model.featurize([rows[i] for i in part])
        logits, em, mask = model(model.collate(feats))
        paths, intent, conf = decode_with_confidence(model, logits, em, mask)
        tags = [[model.labels.tags[j] for j in p] for p in paths]
        if hasattr(model, "postprocess"):
            tags = model.postprocess(feats, tags)
        for i, a, b, c in zip(part, tags, intent, conf):
            out[i] = (a, model.labels.intents[b], c)
    return out


# ---------- các bước ----------
def name_of(run):
    m = re.match(r"(.+)_s(\d+)_", Path(run).name)
    return m.group(1), int(m.group(2))


def step_predict(args):
    fam, seed = name_of(args.run)
    model, t0 = load(args), time.time()
    with open(CACHE / f"pred_{fam}_{args.variant}_s{seed}.jsonl", "w", encoding="utf-8") as f:
        for s in SETS:
            rows = read_jsonl(DATA / "eval_sets" / "dev" / f"{s}.jsonl")
            for r, (tags, intent, conf) in zip(rows, understand(model, rows)):
                f.write(json.dumps({"set": s, "id": r["id"], "tags": tags, "intent": intent, "conf": round(conf, 6)},
                                   ensure_ascii=False) + "\n")
    print(fam, seed, args.variant, round(time.time() - t0, 1), "s", flush=True)


def step_cost(args):
    """Kích thước file, RAM của tiến trình và độ trễ mỗi câu (gồm tách subword, mô hình, Viterbi và dựng bản tin)."""
    proc, base = psutil.Process(), psutil.Process().memory_info().rss
    if args.core >= 0:
        proc.cpu_affinity([args.core])
    model, restore = load(args), None
    if args.fix_first:
        from normalize_baseline import Normalizer
        restore = Normalizer(read_jsonl(DATA / "train.jsonl")).restore
    gc.collect()
    rows = [r for r in read_jsonl(DATA / "eval_sets" / "dev" / "orig.jsonl") if vnslu_domain(r["intent"]) == "smarthome"]
    ms = []
    for r in rows[:20] + rows[:args.n]:                         # 20 câu đầu chỉ để khởi động
        t0 = time.perf_counter()
        r = {**r, "tokens": restore(r["tokens"])} if restore else r
        (tags, intent, conf), = understand(model, [r])
        message(r["tokens"], tags, intent, conf, 0.5)
        ms.append(1000 * (time.perf_counter() - t0))
    ms = sorted(ms[20:])
    bat = psutil.sensors_battery()
    fam, _ = name_of(args.run)
    emb = model.enc.embeddings.word_embeddings if hasattr(model, "enc") else model.emb
    variant = args.variant + "-fixfirst" * args.fix_first
    res = {"model": fam, "variant": variant, "threads": args.threads, "core": args.core, "n": len(ms), "vocab": emb.weight.shape[0],
           "file_mb": packed(args.run, args.variant).stat().st_size / 1e6, "ram_mb": proc.memory_info().rss / 1e6,
           "ram_import_mb": base / 1e6, "ms_median": st.median(ms), "ms_p95": ms[int(0.95 * len(ms))],
           "on_battery": bool(bat and not bat.power_plugged)}
    print(json.dumps(res), flush=True)
    with open(CACHE / "cost.jsonl", "a", encoding="utf-8") as f:        # chạy lại thì thêm dòng; report lấy trung bình
        f.write(json.dumps(res) + "\n")


def load_preds():
    """{tên hệ: (thư mục câu đầu vào, [mỗi seed: {tập: {id: (nhãn, intent, tin cậy)}}])}.

    Bốn hệ đầu dùng lại dự đoán đã lưu khi đánh giá độ bền nên không có độ tin cậy. Trọng số của mô hình cuối không có
    trên máy đo; phép nén được thử trên XLM-R + A + B, cùng kiến trúc và cùng số tham số.
    """
    def saved(pattern, folder):
        runs = [p for p in ROOT.glob(pattern) if (p / folder / "orig.jsonl").exists()]
        runs.sort(key=lambda p: name_of(p)[1])
        assert [name_of(p)[1] for p in runs] == [42, 43, 44], runs
        return [{s: {r["id"]: (r["pred_tags"], r["pred_intent"], None) for r in read_jsonl(p / folder / f"{s}.jsonl")}
                 for s in SETS} for p in runs]

    def measured(key):
        out = []
        for f in sorted(CACHE.glob(f"pred_{key}_s4?.jsonl")):
            out.append({s: {} for s in SETS})
            for r in read_jsonl(f):
                out[-1][r["set"]][r["id"]] = (r["tags"], r["intent"], r["conf"])
        return out

    kaggle = "experiments/kaggle/*/unz/runs/"
    return {
        "XLM-R": ("dev", saved(kaggle + "b2_xlmr_s4?_*", "suite_preds")),
        "XLM-R + A + B": ("dev", saved(kaggle + "g4_b2_sub0.5_noise0.5_s4?_*", "suite_preds")),
        "Mô hình cuối": ("dev", saved(kaggle + "p04_r4_s4?_*", "suite_preds")),
        "BiLSTM + sửa câu trước": ("dev_norm", saved("experiments/runs/b1_bilstm_wd_s4?_*", "suite_preds_dev_norm")),
        "BiLSTM": ("dev", measured("b1_bilstm_wd_fp32")),
        "BiLSTM int8": ("dev", measured("b1_bilstm_wd_int8")),
        "XLM-R + A + B, cắt từ điển": ("dev", measured("g4_b2_sub0.5_noise0.5_trim")),
        "XLM-R + A + B, cắt từ điển + int8": ("dev", measured("g4_b2_sub0.5_noise0.5_trim-int8")),
        "XLM-R + A + B, cắt từ điển + int8 mọi lớp": ("dev", measured("g4_b2_sub0.5_noise0.5_trim-int8-all")),
    }


def message(tokens, tags, intent, conf=None, min_conf=0.0):
    """Thứ thật sự được gửi đi: (trạng thái, topic, payload), hoặc chỉ (trạng thái,) khi hỏi lại hay không làm gì."""
    cmd = to_command(tokens, tags, intent, 1.0 if conf is None else conf, min_conf)
    return (cmd["status"], *to_mqtt(cmd)) if cmd["status"] == "send" else (cmd["status"],)


def outcome(want, got):
    """Câu nhà thông minh: sent_right / sent_wrong / ask / missed.  Câu trợ lý ảo: false_trigger / quiet."""
    if want[0] == "none":
        return "false_trigger" if got[0] == "send" else "quiet"
    if got[0] != "send":
        return "ask" if got[0] == "ask" else "missed"
    return "sent_right" if got == want else "sent_wrong"


def step_report(args):
    """Lệnh đúng = bản tin gửi đi trùng với bản tin dựng từ nhãn của CÂU SẠCH; câu không nêu thiết bị thì đúng là hỏi lại."""
    gold = read_jsonl(DATA / "eval_sets" / "dev" / "orig.jsonl")
    want = [message(r["tokens"], r["tags"], r["intent"]) for r in gold]
    home = np.array([w[0] != "none" for w in want])
    res = {"n_smarthome": int(home.sum()), "n_dev": len(gold), "commands": {}, "threshold": {}, "bootstrap": {}}
    names = {" ".join(r["tokens"][a:b]).lower() for r in read_jsonl(DATA / "train.jsonl")
             for typ, a, b in strict_spans(r["tags"]) if typ in ("device", "living_space")}
    res["names_in_train"], res["addresses"] = len(names), len({slug(n) for n in names})     # hai số bằng nhau: không trùng địa chỉ
    # mức trần khi đoán đúng mọi nhãn: tên thiết bị bị viết tắt ("van nc") thì địa chỉ vẫn sai
    res["ceiling"] = {}
    for s in SETS:
        noisy = {r["id"]: r["tokens"] for r in read_jsonl(DATA / "eval_sets" / "dev" / f"{s}.jsonl")}
        ok = [message(noisy[r["id"]], r["tags"], r["intent"]) == w for r, w in zip(gold, want)]
        res["ceiling"][s] = {"command_acc": 100 * np.array(ok)[home].mean(), "wrong_address": int((~np.array(ok))[home].sum())}
    right = {}
    for name, (folder, seeds) in load_preds().items():
        for s in SETS if seeds else ():
            rows = {r["id"]: r["tokens"] for r in read_jsonl(DATA / "eval_sets" / folder / f"{s}.jsonl")}

            def outcomes(c):
                return [[outcome(w, message(rows[r["id"]], *p[s][r["id"]], c)) for w, r in zip(want, gold)] for p in seeds]
            got = [[message(rows[r["id"]], *p[s][r["id"]]) for r in gold] for p in seeds]
            right[name, s] = np.array([[g == w for g, w in zip(x, want)] for x in got], float)[:, home]
            acc, oc = 100 * right[name, s].mean(1), outcomes(0)
            ev = [evaluate(gold, [p[s][r["id"]][0] for r in gold], [p[s][r["id"]][1] for r in gold]) for p in seeds]
            res["commands"][f"{name} | {s}"] = {
                "seeds": len(seeds), "command_acc": [acc.mean(), acc.std(ddof=1) if len(acc) > 1 else 0.0],
                "slot_f1_dev": 100 * st.mean(e["slot_f1"] for e in ev), "intent_dev": 100 * st.mean(e["intent_acc"] for e in ev),
                **{k: st.mean(x.count(k) for x in oc) for k in ("sent_wrong", "ask", "missed", "false_trigger")}}
            if seeds[0][s][gold[0]["id"]][2] is not None:
                for c in (0, 0.5, 0.7, 0.9, 0.95):
                    n = Counter(k for x in outcomes(c) for k in x)
                    m = sum(n[k] for k in ("sent_right", "sent_wrong", "ask", "missed"))
                    res["threshold"][f"{name} | {s} | {c}"] = {
                        **{k: 100 * n[k] / m for k in ("sent_right", "sent_wrong", "ask", "missed")},
                        "false_trigger": 100 * n["false_trigger"] / (n["false_trigger"] + n["quiet"])}
    # paired bootstrap theo câu và hiệu chỉnh Holm trên mọi so sánh ở đây, như các phép so khác của đồ án
    from ablation_analysis import holm
    rows = []
    idx = np.random.default_rng(0).integers(0, home.sum(), (10000, home.sum()))
    for a, b in (("Mô hình cuối", "BiLSTM"), ("Mô hình cuối", "BiLSTM + sửa câu trước"), ("Mô hình cuối", "XLM-R"),
                 ("XLM-R + A + B, cắt từ điển", "XLM-R + A + B"), ("XLM-R + A + B, cắt từ điển + int8", "XLM-R + A + B"),
                 ("XLM-R + A + B, cắt từ điển + int8 mọi lớp", "XLM-R + A + B"), ("BiLSTM int8", "BiLSTM")):
        for s in SETS if (a, "orig") in right and (b, "orig") in right else ():
            d = 100 * (right[a, s].mean(0) - right[b, s].mean(0))
            boot = d[idx].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"name": f"{a} − {b} | {s}", "diff": d.mean(), "ci95": [lo, hi],
                         "p": float(min(1.0, 2 * max(min((boot <= 0).mean(), (boot >= 0).mean()), 1 / len(boot))))})
    holm(rows)
    res["bootstrap"] = {r.pop("name"): r for r in rows}
    runs = defaultdict(list)
    for c in read_jsonl(CACHE / "cost.jsonl"):
        runs[c["model"], c["variant"], c["threads"], c.setdefault("core", -1)].append(c)
    res["cost"] = [{**g[0], "repeats": len(g), **{k: st.mean(c[k] for c in g) for k in ("ram_mb", "ms_median", "ms_p95")}}
                   for _, g in sorted(runs.items())]
    (ROOT / "docs" / "iot_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for part in ("commands", "threshold", "bootstrap"):
        print(f"== {part}")
        for k, v in res[part].items():
            print(f"{k:42s}", {a: b if isinstance(b, bool) else np.round(b, 4).tolist() for a, b in v.items()})
    for c in res["cost"]:
        print({k: round(v, 1) if isinstance(v, float) else v for k, v in c.items()})


def step_demo(args):
    tokens = re.findall(r"\d+%|\w+|[^\w\s]", args.text.lower())
    (tags, intent, conf), = understand(load(args), [{"tokens": tokens, "tags": ["O"] * len(tokens), "intent": ""}])
    cmd = to_command(tokens, tags, intent, conf, args.min_conf)
    print("câu      ", " ".join(tokens), "\nintent   ", intent, "\nnhãn     ", " ".join(tags), f"\ntin cậy   {conf:.3f}")
    print("lệnh     ", json.dumps(cmd, ensure_ascii=False))
    if cmd["status"] == "send":
        print("MQTT     ", *to_mqtt(cmd))


def main():
    steps = {"export": step_export, "predict": step_predict, "cost": step_cost, "report": step_report, "demo": step_demo}
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=list(steps))
    ap.add_argument("--run", help="thư mục run đã huấn luyện")
    ap.add_argument("--variant", default="fp32", choices=["fp32", "int8", "trim", "trim-int8", "trim-int8-all"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n", type=int, default=200, help="số câu đo độ trễ")
    ap.add_argument("--core", type=int, default=-1, help="cost: ghim vào một nhân CPU, ví dụ một nhân tiết kiệm điện")
    ap.add_argument("--fix_first", action="store_true", help="cost: tính cả bước sửa câu trước khi vào mô hình")
    ap.add_argument("--text")
    ap.add_argument("--min_conf", type=float, default=0.5)
    args = ap.parse_args()
    steps[args.step](args)


if __name__ == "__main__":
    main()
