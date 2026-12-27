"""Huấn luyện + đánh giá một cấu hình, một seed (GĐ2+).

Chạy:  python -I -X utf8 train.py --config configs/b1_bilstm.yaml --seed 42 [--max_steps N] [--tag xyz] [--no_test]
Output: experiments/runs/<run_id>/{config.yaml, labels.json, metrics.json, env.json, train_log.csv, train_steps.csv,
                                   pred_dev.jsonl, pred_dev_nodiac.jsonl, [pred_test.jsonl], model.pt}
Quy tắc test: metric trên test CHỈ được tính khi config có `eval_test: true`
(dùng cho reproduction check PhoATIS). VN-SLU: chỉ lưu dự đoán test, chấm ở GĐ3.
P0-B (docs/spec_p0b_instrumentation.md): `predict_test: false` hoặc --no_test -> không dự đoán test (mặc định cho
config GĐ5); log chi tiết (train_steps.csv, cột mới của train_log.csv, env.json); tùy chọn head_lr, crf_lr,
lr_schedule_epochs, warmup_ratio, llrd, wd_exclude_bias_norm (slu/optim.py). Tắt hết tùy chọn mới thì huấn luyện
bit-giống bản cũ.
"""
import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from slu.data import Labels, load_dataset, no_diacritics  # noqa: E402
from slu.metrics import build_value_index, evaluate, vnslu_domain  # noqa: E402


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    os.environ["PYTHONHASHSEED"] = str(s)


def write_preds(path, rows, tags, intents):
    with open(path, "w", encoding="utf-8") as f:
        for r, t, i in zip(rows, tags, intents):
            f.write(json.dumps({"id": r.get("id"), "pred_intent": i, "pred_tags": t}, ensure_ascii=False) + "\n")


def log_csv(row):
    p = ROOT / "experiments" / "log.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "phase", "model", "data", "split", "seed", "metrics", "config"])
        w.writerow(row)


# ---------------- mô hình neural ----------------
def build_neural(cfg, labels, train):
    t = cfg["model"]["type"]
    if t == "bilstm":
        from slu.models.bilstm import BiLSTMJoint
        return BiLSTMJoint(cfg, labels, train)
    if t == "small_transformer":
        from slu.models.small_transformer import SmallTransformerJoint
        return SmallTransformerJoint(cfg, labels, train)
    if t == "transformer":
        from slu.models.transformer import TransformerJoint
        return TransformerJoint(cfg, labels)
    raise ValueError(t)


def batches(feats, bs, shuffle):
    idx = list(range(len(feats)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [feats[j] for j in idx[i:i + bs]]


def to_dev(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def predict_neural(model, feats, labels, bs, device, with_loss=False):
    """with_loss (P0-B): thêm dev loss trung bình theo câu, tính trong cùng lượt forward. Nhãn lạ -> UNK / O như
    khi huấn luyện; B3 tính ở mức từ."""
    model.eval()
    tags_out, int_out = [], []
    ce_sum = nll_sum = 0.0
    for b in batches(feats, bs, False):
        b = to_dev(model.collate(b), device)
        il, em, mask = model(b)
        int_out += [labels.intents[i] for i in il.argmax(-1).tolist()]
        tags_out += [[labels.tags[i] for i in p] for p in model.crf.decode(em, mask)]
        if with_loss:
            ce_sum += torch.nn.functional.cross_entropy(il, b["intent"], reduction="sum").item()
            nll_sum += (model.crf._logZ(em, mask) - model.crf._score(em, b["tags"], mask)).sum().item()
    if hasattr(model, "postprocess"):
        tags_out = model.postprocess(feats, tags_out)
    if with_loss:
        return tags_out, int_out, {"dev_loss_intent": ce_sum / len(feats), "dev_loss_slot": nll_sum / len(feats)}
    return tags_out, int_out


def patience_of(tr):
    """Không có khóa -> không early stop (như cũ). P0-B: null hoặc 0 cũng = tắt (recipe ngân sách cố định)."""
    return tr.get("patience", 10 ** 9) or 10 ** 9


def train_neural(cfg, model, labels, train, dev, run_dir, device, max_steps, metric_kw, seed=42):
    from slu.instrument import CsvLog, Monitor, crf_stats, gpu_mem_gb
    from slu.optim import build_optimizer, lr_by_group, lr_columns
    tr = cfg["train"]
    model.to(device)
    f_train, f_dev = model.featurize(train), model.featurize(dev)
    from slu.augment import Augmenter
    aug = Augmenter(cfg.get("augment"), train, seed)        # GĐ4: augment lại train mỗi epoch
    bs = tr["batch_size"]
    opt, sched, oinfo = build_optimizer(cfg, model, (len(f_train) + bs - 1) // bs)
    print("optim", json.dumps({k: v for k, v in oinfo.items() if k != "groups"}),
          " | ".join(f"{g['group']} lr {g['lr']:.2e} wd {g['weight_decay']} ({g['n_params']:,})" for g in oinfo["groups"]),
          flush=True)
    envp = run_dir / "env.json"                              # main() đã ghi env.json; thêm cấu hình optimizer
    if envp.exists():
        envp.write_text(json.dumps({**json.loads(envp.read_text(encoding="utf-8")), "optim": oinfo}, ensure_ascii=False,
                                   indent=1), encoding="utf-8")
    c = tr.get("intent_loss_coef", 0.5)
    ce = torch.nn.CrossEntropyLoss()
    max_norm = tr.get("max_grad_norm", 1.0)
    patience = patience_of(tr)
    log_every, log_upd = tr.get("log_every", 50), tr.get("log_update_ratio", True)
    mon, lr_cols = Monitor(model), lr_columns(opt)
    ep_log, step_log = CsvLog(run_dir / "train_log.csv"), CsvLog(run_dir / "train_steps.csv")
    best, best_state, bad, step = -1, None, 0, 0
    for ep in range(1, tr["epochs"] + 1):
        t0, tot = time.time(), 0.0
        if aug:
            f_train = model.featurize(aug.epoch(ep))
        nb = (len(f_train) + bs - 1) // bs
        model.train()
        e_int = e_slot = 0.0; e_n = e_clip = 0; e_gn = []            # cộng dồn theo epoch
        w_loss = w_int = w_slot = 0.0; w_n = 0                        # cộng dồn từ dòng train_steps trước
        for bi, b in enumerate(batches(f_train, bs, True)):
            b = to_dev(model.collate(b), device)
            il, em, mask = model(b)
            l_int = ce(il, b["intent"])
            t_int = c * l_int                                     # giữ đúng thứ tự phép tính của bản cũ
            l_slot = model.crf.nll(em, b["tags"], mask)
            loss = t_int + (1 - c) * l_slot
            opt.zero_grad()
            loss.backward()
            is_log = (step + 1) % log_every == 0 or bi == nb - 1 or bool(max_steps and step + 1 >= max_steps)
            gn = mon.grad_norms() if is_log else None             # trước clipping
            g_tot = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item()
            lrs = lr_by_group(opt, lr_cols) if is_log else None   # LR dùng cho bước này
            before = mon.snapshot() if is_log and log_upd else None
            opt.step()
            if sched:
                sched.step()
            lv = loss.item()
            tot += lv
            step += 1
            li, ls = l_int.item(), l_slot.item()
            e_int += li; e_slot += ls; e_n += 1; e_gn.append(g_tot); e_clip += g_tot > max_norm
            w_loss += lv; w_int += li; w_slot += ls; w_n += 1
            if is_log:
                row = {"step": step, "epoch": ep, "loss": w_loss / w_n, "loss_intent": w_int / w_n,
                       "loss_slot": w_slot / w_n, **lrs, "gn_total": g_tot, "clipped": int(g_tot > max_norm), **gn}
                if before is not None:
                    row.update(mon.update_ratio(before))
                    del before
                step_log.write(row)
                last_lrs = lrs
                w_loss = w_int = w_slot = 0.0; w_n = 0
            if max_steps and step >= max_steps:
                break
        t_train = time.time() - t0
        tags, ints, dloss = predict_neural(model, f_dev, labels, tr.get("eval_batch_size", 64), device, with_loss=True)
        m = evaluate(dev, tags, ints, **metric_kw)
        sel = m[tr.get("select_metric", "mean_intent_slot")]
        row = {"epoch": ep, "loss": tot, "sec": round(time.time() - t0, 1), "dev_intent": m["intent_acc"],
               "dev_slot_f1": m["slot_f1"], "dev_utt": m["utt_acc"], "select": sel}
        cs = crf_stats(model.crf.trans, model.crf.start, labels.tags)
        row.update({"loss_intent": e_int / e_n, "loss_slot": e_slot / e_n, **dloss,
                    "train_sec": round(t_train, 1), "eval_sec": round(row["sec"] - t_train, 1), **last_lrs,
                    "gnorm_mean": sum(e_gn) / e_n, "gnorm_max": max(e_gn), "clip_frac": e_clip / e_n,
                    "crf_bi": cs["B_to_I"], "crf_invalid": cs["invalid_mean"], "crf_start_i": cs["start_to_I"],
                    "crf_max_abs": cs["max_abs"], "gpu_mem_gb": gpu_mem_gb(device)})
        ep_log.write(row)
        print(f"ep {ep:3d} loss {tot:9.2f} {time.time()-t0:6.1f}s dev intent {m['intent_acc']:.4f} "
              f"slotF1 {m['slot_f1']:.4f} utt {m['utt_acc']:.4f}", flush=True)
        print(f"        CE {row['loss_intent']:.4f} NLL {row['loss_slot']:.4f} | dev CE {dloss['dev_loss_intent']:.4f} "
              f"NLL {dloss['dev_loss_slot']:.4f} | gnorm {row['gnorm_mean']:.2f} clip {100 * row['clip_frac']:.0f}% | "
              f"CRF B→I {cs['B_to_I']:+.2f} sai luật {cs['invalid_mean']:+.2f} max|T| {cs['max_abs']:.2f}", flush=True)
        if sel > best:
            best, bad = sel, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= patience:
                print(f"early stop at epoch {ep}")
                break
        if max_steps and step >= max_steps:
            break
    ep_log.close(); step_log.close()
    model.load_state_dict(best_state)
    return lambda rows: predict_neural(model, model.featurize(rows), labels, tr.get("eval_batch_size", 64), device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_steps", type=int, default=0, help="chạy thử: dừng sau N bước")
    ap.add_argument("--tag", default="")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--out_root", default=str(ROOT / "experiments" / "runs"))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no_test", action="store_true", help="P0-B: không dự đoán test (như predict_test: false)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    name = Path(args.config).stem
    run_id = f"{name}_s{args.seed}{'_' + args.tag if args.tag else ''}_{time.strftime('%m%d-%H%M%S')}"
    run_dir = Path(args.out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    do_test = cfg.get("predict_test", True) and not args.no_test
    yaml.safe_dump({**cfg, "_seed": args.seed, "_max_steps": args.max_steps, "_predict_test": do_test},
                   open(run_dir / "config.yaml", "w", encoding="utf-8"), allow_unicode=True)

    ds = load_dataset(cfg["data"]["name"], args.data_root)
    train, dev, test = ds["train"], ds["dev"], ds["test"]
    if cfg["data"].get("train_limit"):
        train = train[:cfg["data"]["train_limit"]]
    labels = Labels(train)
    (run_dir / "labels.json").write_text(json.dumps(labels.to_dict(), ensure_ascii=False), encoding="utf-8")
    vidx = build_value_index(train)
    dom = vnslu_domain if cfg["data"]["name"] == "vnslu" else None
    kw = {"value_index": vidx, "domain_fn": dom}
    dev_nd = no_diacritics(dev)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"run {run_id} | device {device} | train {len(train)} dev {len(dev)} test {len(test)}"
          f"{'' if do_test else ' (không dự đoán test)'}", flush=True)
    from slu.instrument import env_info
    env = env_info(device)
    (run_dir / "env.json").write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding="utf-8")
    print("env", json.dumps(env, ensure_ascii=False), flush=True)

    t0 = time.time()
    if cfg["model"]["type"] == "classic":
        from slu.models.classic import ClassicJoint
        model = ClassicJoint(cfg, args.seed)
        model.fit(train)
        predict = model.predict
    else:
        model = build_neural(cfg, labels, train)
        predict = train_neural(cfg, model, labels, train, dev, run_dir, device, args.max_steps, kw, args.seed)
    train_sec = time.time() - t0

    env = {**json.loads((run_dir / "env.json").read_text(encoding="utf-8")), "train_sec": round(train_sec, 1)}
    (run_dir / "env.json").write_text(json.dumps(env, ensure_ascii=False, indent=1), encoding="utf-8")
    out = {"train_sec": round(train_sec, 1)}
    splits = [("dev", dev, None), ("dev_nodiac", dev_nd, [r["tokens"] for r in dev])] + ([("test", test, None)] if do_test else [])
    for split, rows, gtok in splits:
        tags, ints = predict(rows)
        write_preds(run_dir / f"pred_{split}.jsonl", rows, tags, ints)
        if split != "test" or cfg.get("eval_test", False):
            out[split] = evaluate(rows, tags, ints, group_tokens=gtok, **kw)
    (run_dir / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if cfg["model"]["type"] != "classic" and cfg.get("save_model", True) and not args.max_steps:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, run_dir / "model.pt")
    for split in [s for s in ("dev", "dev_nodiac", "test") if s in out]:
        m = out[split]
        brief = {k: m[k] for k in ("intent_acc", "slot_f1", "utt_acc") if k in m}
        if "recall_by_group" in m:
            brief.update(gap=m["gap_seen_minus_unseen"], rec=m["recall_by_group"])
        print(split, json.dumps(brief, ensure_ascii=False))
        log_csv([time.strftime("%Y-%m-%d %H:%M:%S"), cfg.get("phase", "GD2"), name, cfg["data"]["name"], split,
                 args.seed, json.dumps(m, ensure_ascii=False), json.dumps({"run_id": run_id, "max_steps": args.max_steps})])
    print("done", run_dir, f"{train_sec/60:.1f} min")


if __name__ == "__main__":
    main()
