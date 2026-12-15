"""P0-4 (docs/spec_p04_lr_schedule.md): phân tích các recipe lịch LR và LR riêng cho CRF, áp luật chọn ĐẶT TRƯỚC
(spec §5, docs/gd5_preregistration.md) một cách tự động, in recipe được chọn kèm lý do.

Đọc  : run GĐ4 của R0 (g4_b2_sub0.5_noise0.5) và các run p04_* trong experiments/runs/, experiments/kaggle/*/unz/runs/.
       CHỈ dev. Mọi file mở qua _guard (đường dẫn chứa "test" -> dừng). Không mở pred_test.jsonl, suite_preds_test/.
Ghi  : docs/p04_results.json, docs/p04_tables.md (bảng tự sinh; phần diễn giải viết tay ở docs/p04_results.md),
       docs/fig/p04/*.{png,svg}.
Chạy : python -I -X utf8 scripts/p04_analysis.py [--no-boot] [--no-fig]
       --alias R1=g4_b2_noise_q0.5 ...  chỉ để KIỂM TRA CODE trên run cũ (kết quả ghi vào scratch, không vào docs/).
"""
import argparse
import csv
import glob
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

_argv, sys.argv = sys.argv, sys.argv[:1]          # bootstrap_gd4 đọc sys.argv lúc import ("test" -> split test)
import bootstrap_gd4 as bs  # noqa: E402
sys.argv = _argv
assert bs.SPLIT == "dev" and "test" not in str(bs.SETS.relative_to(ROOT)).lower()


# ---------------------------------------------------------------- đọc file (chặn test)
def _guard(p):
    rel = str(Path(p).resolve().relative_to(ROOT)).lower()
    assert "test" not in rel, f"P0-4 không được đọc file test: {rel}"
    return p


def read_jsonl(p):
    with open(_guard(p), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def read_json(p):
    with open(_guard(p), encoding="utf-8") as f:
        return json.load(f)


def read_csv(p):
    with open(_guard(p), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_yaml(p):
    import yaml
    with open(_guard(p), encoding="utf-8") as f:
        return yaml.safe_load(f)


bs.read_jsonl = read_jsonl                         # bootstrap cũng đi qua _guard

# ---------------------------------------------------------------- khai báo
RECIPES = {"R0": "g4_b2_sub0.5_noise0.5", "R1": "p04_r1", "R2": "p04_r2", "R3": "p04_r3",
           "R4": "p04_r4", "R5": "p04_r5", "R0-log": "p04_r0log", "E-clip": "p04_eclip"}
SELECTABLE = ("R0", "R1", "R2", "R3", "R4", "R5")  # cần đủ 3 seed + suite
SEEDS = (42, 43, 44)
NB = 421                                           # số batch/epoch của B2 + A + B (train 13.447 câu, batch 32)
# Bảng màu tham chiếu (dataviz). Màu đi theo recipe: R0 giữ cam của B2 + A + B như các hình P0-A.
COLOR = {"R0": "#f47230", "R0-log": "#f47230", "R1": "#257de0", "R2": "#00b894", "R3": "#f2a600",
         "R4": "#ee7fac", "R5": "#008a17", "E-clip": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Luật §5 (điểm phần trăm -> tỉ lệ)
TOL_SLOT, TOL_SEL_LCB, TOL_INTENT = 0.003, -0.01, 0.005
CRF_BI_MIN, CRF_INVALID_MAX = 0.5, -0.5


# ---------------------------------------------------------------- lịch LR (tất định, từ config)
def peaks(tr):
    """LR đỉnh theo nhóm, đúng như slu/optim.param_groups (LLRD không áp cho head/CRF)."""
    lr = tr["lr"]
    head = lr if tr.get("head_lr") is None else tr["head_lr"]
    crf = head if tr.get("crf_lr") is None else tr["crf_lr"]
    return {"encoder": lr, "head": head, "crf": crf}


def sched_of(tr, nb):
    T = (tr.get("lr_schedule_epochs") or tr["epochs"]) * nb
    w = math.ceil(round(tr["warmup_ratio"] * T, 9)) if tr.get("warmup_ratio") is not None else tr.get("warmup_steps", 0)
    return w, T


def mult(t, w, T):
    """Hệ số của get_linear_schedule_with_warmup tại bước t (0-based, LR dùng cho bước t+1)."""
    t = np.asarray(t, float)
    return np.where(t < w, t / max(1, w), np.maximum(0.0, (T - t) / max(1, T - w)))


def sum_lr(tr, nb, n_steps, group="crf"):
    w, T = sched_of(tr, nb)
    return float(peaks(tr)[group] * mult(np.arange(n_steps), w, T).sum())


# ---------------------------------------------------------------- nạp run
def discover(warn):
    paths = glob.glob(str(ROOT / "experiments/runs/*/train_log.csv")) + \
        glob.glob(str(ROOT / "experiments/kaggle/*/unz/runs/*/train_log.csv"))
    seen, by_fam = {}, defaultdict(list)
    for p in sorted(paths):
        d = Path(p).parent
        m = re.match(r"^(.*)_s(\d+)_\d{4}-\d{6}$", d.name)
        if not m:
            continue
        raw = Path(_guard(p)).read_text(encoding="utf-8")
        if d.name in seen:
            if seen[d.name] != raw:
                raise SystemExit(f"Run trùng tên nhưng log khác nhau: {d.name}")
            continue
        seen[d.name] = raw
        by_fam[m.group(1)].append((int(m.group(2)), d))
    return by_fam


def load_run(seed, d, nb_default=NB):
    cfg = read_yaml(d / "config.yaml")
    tr = cfg["train"]
    log = read_csv(d / "train_log.csv")
    sel = [float(r["select"]) for r in log]
    best = sel.index(max(sel)) + 1                         # epoch đầu tiên đạt max (khớp '>' ngặt trong train.py)
    env = read_json(d / "env.json") if (d / "env.json").exists() else {}
    nb = env.get("optim", {}).get("n_batches", nb_default)
    n_ep = len(log)
    r = {"name": d.name, "dir": d, "seed": seed, "cfg": cfg, "tr": tr, "nb": nb, "log": log, "best": best,
         "n_epochs": n_ep, "steps_run": n_ep * nb, "steps_best": best * nb,
         "sumlr_crf_best": sum_lr(tr, nb, best * nb, "crf"), "sumlr_enc_best": sum_lr(tr, nb, best * nb, "encoder"),
         "sumlr_crf_run": sum_lr(tr, nb, n_ep * nb, "crf")}
    r["train_min"] = (env["train_sec"] if "train_sec" in env else sum(float(x["sec"]) for x in log)) / 60
    if (d / "metrics.json").exists():
        m = read_json(d / "metrics.json")["dev"]
        r.update(intent=m["intent_acc"], slot=m["slot_f1"], utt=m["utt_acc"])
    if (d / "suite.json").exists():
        su = read_json(d / "suite.json")
        r["suite"] = {k: v["slot_f1"] for k, v in su["sets"].items()}
        r["suite_intent"] = {k: v["intent_acc"] for k, v in su["sets"].items()}
        r["suite_min"] = su.get("sec", 0) / 60
        st = bs.sent_stats(d, "swap_unseen", "cf_ln", "raw")
        r["swap_unseen_cfln"] = float(bs.score(np.array(list(st.values()), float).sum(0), "cf_ln"))
    if (d / "pred_dev.jsonl").exists():
        r["invalid_I"], r["n_I"] = bs_invalid(read_jsonl(d / "pred_dev.jsonl"))
    b = log[best - 1]
    if "crf_bi" in b:
        r["crf"] = {k: float(b[k]) for k in ("crf_bi", "crf_invalid", "crf_start_i", "crf_max_abs")}
    if (d / "train_steps.csv").exists():
        r["steps"] = read_csv(d / "train_steps.csv")
        check_schedule(r, env)
    return r


def bs_invalid(pred_rows):
    """Số nhãn I- sai luật (I-X không đứng sau B-X/I-X), như training_dynamics.invalid_I (bảng T2)."""
    bad = tot = 0
    for p in pred_rows:
        prev = "O"
        for t in p["pred_tags"]:
            if t.startswith("I-"):
                tot += 1
                bad += prev not in ("B-" + t[2:], t)
            prev = t
    return bad, tot


def check_schedule(r, env):
    """LR ghi trong train_steps.csv phải khớp lịch tính từ config (kiểm tra lịch đã chạy đúng như spec)."""
    tr, nb = r["tr"], r["nb"]
    w, T = sched_of(tr, nb)
    o = env.get("optim", {})
    assert o.get("warmup_steps", w) == w and o.get("schedule_steps", T) == T, (r["name"], o, w, T)
    pk = peaks(tr)
    for row in r["steps"]:
        t = int(row["step"]) - 1
        for g in ("encoder", "head", "crf"):
            col = f"lr_{g}"
            if col in row and row[col] != "":
                want = pk[g] * float(mult(t, w, T))
                got = float(row[col])
                assert abs(got - want) <= 1e-12 + 1e-6 * want, (r["name"], t, g, got, want)


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    a = np.array(xs, float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def summarize(runs):
    out = {"seeds": [r["seed"] for r in runs], "runs": [r["name"] for r in runs]}
    keys = {"intent": lambda r: r.get("intent"), "slot": lambda r: r.get("slot"), "utt": lambda r: r.get("utt"),
            "select_mixed_0.3": lambda r: r.get("suite", {}).get("select_mixed_0.3"),
            "mixed_0.3": lambda r: r.get("suite", {}).get("mixed_0.3"),
            "vilex_1x": lambda r: r.get("suite", {}).get("vilex_1x"),
            "vilex_3x": lambda r: r.get("suite", {}).get("vilex_3x"),
            "swap_unseen_cfln": lambda r: r.get("swap_unseen_cfln"),
            "best_epoch": lambda r: r["best"], "n_epochs": lambda r: r["n_epochs"],
            "steps_run": lambda r: r["steps_run"], "steps_best": lambda r: r["steps_best"],
            "sumlr_crf_best": lambda r: r["sumlr_crf_best"], "sumlr_enc_best": lambda r: r["sumlr_enc_best"],
            "train_min": lambda r: r["train_min"], "suite_min": lambda r: r.get("suite_min"),
            "crf_bi": lambda r: r.get("crf", {}).get("crf_bi"), "crf_invalid": lambda r: r.get("crf", {}).get("crf_invalid"),
            "crf_start_i": lambda r: r.get("crf", {}).get("crf_start_i"),
            "crf_max_abs": lambda r: r.get("crf", {}).get("crf_max_abs")}
    for k, f in keys.items():
        m, s = mean_sd([f(r) for r in runs])
        out[k] = {"mean": m, "sd": s, "per_seed": [f(r) for r in runs]}
    out["invalid_I_total"] = sum(r.get("invalid_I", 0) for r in runs) if all("invalid_I" in r for r in runs) else None
    out["n_I_total"] = sum(r.get("n_I", 0) for r in runs) if all("n_I" in r for r in runs) else None
    tr = runs[0]["tr"]
    out["planned_steps"] = tr["epochs"] * runs[0]["nb"] if tr.get("patience") in (None, 0) else None
    out["cost_steps"] = out["planned_steps"] if out["planned_steps"] else out["steps_run"]["mean"]
    w, T = sched_of(tr, runs[0]["nb"])
    out["optim"] = {"epochs": tr["epochs"], "schedule_steps": T, "warmup_steps": w, "weight_decay": tr.get("weight_decay", 0),
                    "llrd": tr.get("llrd"), "lr": tr["lr"], **{f"peak_{g}": v for g, v in peaks(tr).items()},
                    "patience": tr.get("patience"), "max_grad_norm": tr.get("max_grad_norm")}
    return out


# ---------------------------------------------------------------- bootstrap (đúng hàm compare của bootstrap_gd4)
_BOOT = {}


def boot(a, b, set_name, cfg_of, enabled=True):
    key = (a, b, set_name)
    if key not in _BOOT:
        _BOOT[key] = bs.compare((cfg_of[a], set_name, "raw"), (cfg_of[b], set_name, "raw"), "slot_f1") if enabled else None
    return _BOOT[key]


def rule_abc(cand, ref, S, cfg_of, enabled):
    a = S[cand]["slot"]["mean"] >= S[ref]["slot"]["mean"] - TOL_SLOT
    bt = boot(cand, ref, "select_mixed_0.3", cfg_of, enabled)
    b = None if bt is None else bt["ci95"][0] > TOL_SEL_LCB
    c = S[cand]["intent"]["mean"] >= S[ref]["intent"]["mean"] - TOL_INTENT
    return {"a_slot": a, "b_select_mixed_lcb": b, "c_intent": c,
            "slot_diff": S[cand]["slot"]["mean"] - S[ref]["slot"]["mean"],
            "intent_diff": S[cand]["intent"]["mean"] - S[ref]["intent"]["mean"],
            "select_mixed_boot": bt, "pass": bool(a and b and c) if b is not None else None}


def rule_d(cand, S):
    bi, inv = S[cand]["crf_bi"]["mean"], S[cand]["crf_invalid"]["mean"]
    if bi is None or inv is None:
        return {"d_crf": None, "crf_bi": bi, "crf_invalid": inv}
    return {"d_crf": bool(bi >= CRF_BI_MIN and inv <= CRF_INVALID_MAX), "crf_bi": bi, "crf_invalid": inv}


def apply_rules(S, cfg_of, enabled, log):
    res = {"stage1": {}, "stage2": {}, "S_star": None, "F": None, "notes": []}
    ready1 = [k for k in ("R1", "R2", "R3") if k in S]
    missing1 = [k for k in ("R1", "R2", "R3") if k not in S]
    if "R0" not in S:
        res["notes"].append("Thiếu R0 (3 seed GĐ4): không áp được luật.")
        return res
    for k in ready1:
        res["stage1"][k] = {**rule_abc(k, "R0", S, cfg_of, enabled), "cost_steps": S[k]["cost_steps"]}
    if missing1:
        res["notes"].append(f"Giai đoạn 1 chưa đủ run: thiếu {missing1}. Chưa chọn S*.")
        return res
    if not enabled:
        res["notes"].append("--no-boot: không có điều kiện (b), chưa chọn S*.")
        return res
    ok = [k for k in ready1 if res["stage1"][k]["pass"]]
    if ok:
        S_star = sorted(ok, key=lambda k: (S[k]["cost_steps"], -S[k]["slot"]["mean"]))[0]
        why = f"đạt (a)(b)(c): {ok}; ít bước nhất (hòa thì Slot F1 sạch cao hơn) -> {S_star}"
    else:
        S_star, why = "R0", "không recipe nào đạt (a)(b)(c) -> S* = R0"
    res["S_star"], res["S_star_why"] = S_star, why
    log(f"S* = {S_star}: {why}")
    ready2 = [k for k in ("R4", "R5") if k in S]
    if not ready2:
        res["notes"].append("Giai đoạn 2 chưa có run.")
        return res
    for k in ready2:
        base = S[k]["optim"]
        ref = S[S_star]["optim"]
        same = all(base[x] == ref[x] for x in ("epochs", "schedule_steps", "warmup_steps", "weight_decay", "llrd", "lr"))
        res["stage2"][k] = {**rule_abc(k, S_star, S, cfg_of, enabled), **rule_d(k, S), "same_base_as_S_star": same}
        r = res["stage2"][k]
        r["pass"] = bool(r["pass"] and r["d_crf"] and same) if r["pass"] is not None and r["d_crf"] is not None else None
        if not same:
            res["notes"].append(f"{k}: lịch/optimizer khác S* ({base} vs {ref}) -> không hợp lệ.")
    if len(ready2) < 2 and S_star != "R0":
        res["notes"].append(f"Giai đoạn 2 chưa đủ: có {ready2}.")
    p4 = res["stage2"].get("R4", {}).get("pass")
    p5 = res["stage2"].get("R5", {}).get("pass")
    if p4 is None or (S_star != "R0" and p5 is None):
        return res
    if p4 and p5:
        bt = boot("R5", "R4", "orig", cfg_of, enabled)
        res["R5_vs_R4_orig"] = bt
        F = "R5" if S["R5"]["slot"]["mean"] > S["R4"]["slot"]["mean"] and bt["ci95"][0] > 0 else "R4"
        why = "cả R4, R5 đạt; " + ("R5 vượt R4 trên Slot F1 sạch, cận dưới KTC > 0" if F == "R5" else "R5 không vượt R4 rõ -> R4")
    elif p4:
        F, why = "R4", "chỉ R4 đạt"
    elif p5:
        F, why = "R5", "chỉ R5 đạt"
    else:
        F, why = S_star, "R4, R5 không đạt -> F = S*"
    res["F"], res["F_why"] = F, why
    log(f"F = {F}: {why}")
    return res


# ---------------------------------------------------------------- dự đoán D1–D5 (chỉ báo cáo)
def predictions(S, res, cfg_of, enabled):
    out = {}
    d1 = {k: S[k]["crf_max_abs"]["mean"] for k in ("R1", "R2", "R3") if k in S and S[k]["crf_max_abs"]["mean"] is not None}
    if d1:
        out["D1"] = {"max_abs_T_at_best": d1, "holds": all(v <= 0.2 for v in d1.values())}
    if "R4" in S and S["R4"]["crf_bi"]["mean"] is not None:
        out["D2"] = {"crf_bi": S["R4"]["crf_bi"]["mean"], "crf_invalid": S["R4"]["crf_invalid"]["mean"],
                     "holds": S["R4"]["crf_bi"]["mean"] >= CRF_BI_MIN and S["R4"]["crf_invalid"]["mean"] <= CRF_INVALID_MAX}
    s_star = res.get("S_star")
    if s_star and "R4" in S and S[s_star]["invalid_I_total"] is not None and S["R4"]["invalid_I_total"] is not None:
        out["D3"] = {"R4": S["R4"]["invalid_I_total"], s_star: S[s_star]["invalid_I_total"],
                     "holds": S["R4"]["invalid_I_total"] < S[s_star]["invalid_I_total"]}
    if s_star:
        out["D4"] = {"S_star": s_star, "holds": s_star in ("R1", "R2")}
    if s_star and "R4" in S and enabled:
        bt = boot("R4", s_star, "orig", cfg_of, enabled)
        out["D5"] = {"diff": bt["diff"], "ci95": bt["ci95"], "holds": abs(bt["diff"]) < 0.003}
    return out


def r0log_repro(fams, warn):
    """R0-log so với R0 seed 42 của GĐ4: các cột cũ có giống hệt bit không, lệch từ epoch nào."""
    a = [r for r in fams.get("R0-log", []) if r["seed"] == 42]
    b = [r for r in fams.get("R0", []) if r["seed"] == 42]
    if not a or not b:
        return None
    la, lb = a[0]["log"], b[0]["log"]
    cols = ("loss", "dev_intent", "dev_slot_f1", "dev_utt", "select")
    first = None
    for i, (x, y) in enumerate(zip(la, lb)):
        if any(x[c] != y[c] for c in cols):
            first = i + 1
            break
    maxd = {c: max(abs(float(x[c]) - float(y[c])) for x, y in zip(la, lb)) for c in cols}
    return {"epochs": [len(la), len(lb)], "best": [a[0]["best"], b[0]["best"]], "first_diff_epoch": first,
            "identical": first is None and len(la) == len(lb), "max_abs_diff": maxd}


# ---------------------------------------------------------------- bảng md
def pct(x, nd=2):
    return "–" if x is None else f"{100 * x:.{nd}f}".replace(".", ",")


def num(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}".replace(".", ",")


def thou(x):
    return f"{x:,.0f}".replace(",", ".")


def ms(d, f=pct):
    if d["mean"] is None:
        return "–"
    return f"{f(d['mean'])} ± {f(d['sd'])}"


def tick(v):
    return "–" if v is None else ("đạt" if v else "KHÔNG")


def tables(S, res, pred, repro):
    L = ["# P0-4: bảng tự sinh (scripts/p04_analysis.py)", "",
         "Chỉ dev. Trung bình ± độ lệch chuẩn qua seed. Điểm phần trăm, dấu phẩy thập phân.", "",
         "## 1. Chất lượng trên dev", "",
         "| Recipe | seed | Intent | Slot F1 | Utt | select_mixed_0.3 | mixed_0.3 | vilex_1x | vilex_3x | swap_unseen (cf_ln) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    order = [k for k in RECIPES if k in S]
    for k in order:
        s = S[k]
        L.append(f"| {k} | {len(s['seeds'])} | {ms(s['intent'])} | {ms(s['slot'])} | {ms(s['utt'])} | "
                 f"{ms(s['select_mixed_0.3'])} | {ms(s['mixed_0.3'])} | {ms(s['vilex_1x'])} | {ms(s['vilex_3x'])} | "
                 f"{ms(s['swap_unseen_cfln'])} |")
    L += ["", "## 2. Chi phí, lịch LR và CRF tại checkpoint", "",
          "| Recipe | epoch (lịch) | warmup | wd | LLRD | LR CRF | best epoch | bước đã chạy | phút train | ΣLR CRF tại best | "
          "ΣLR encoder tại best | CRF B→I | CRF sai luật | CRF max\\|T\\| | I- sai luật (tổng) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in order:
        s, o = S[k], S[k]["optim"]
        best = "/".join(str(x) for x in s["best_epoch"]["per_seed"])
        L.append(f"| {k} | {o['epochs']} ({thou(o['schedule_steps'])} bước) | {o['warmup_steps']} | {num(o['weight_decay'])} | "
                 f"{num(o['llrd'], 1) if o['llrd'] else '–'} | {o['peak_crf']:.0e} | {best} | {thou(s['steps_run']['mean'])} | "
                 f"{num(s['train_min']['mean'], 1)} | {num(s['sumlr_crf_best']['mean'], 3)} | {num(s['sumlr_enc_best']['mean'], 3)} | "
                 f"{num(s['crf_bi']['mean'])} | {num(s['crf_invalid']['mean'])} | {num(s['crf_max_abs']['mean'])} | "
                 f"{'–' if s['invalid_I_total'] is None else s['invalid_I_total']} / {'–' if s['n_I_total'] is None else thou(s['n_I_total'])} |")
    L += ["", "## 3. Luật chọn (đặt trước)", "",
          "| Giai đoạn | Recipe | so với | Δ Slot F1 | (a) | Δ select_mixed (KTC 95%) | (b) | Δ intent | (c) | (d) CRF | đạt |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st, ref in (("stage1", "R0"), ("stage2", res.get("S_star"))):
        for k, r in res[st].items():
            bt = r["select_mixed_boot"]
            ci = "–" if bt is None else f"{pct(bt['diff'])} [{pct(bt['ci95'][0])}; {pct(bt['ci95'][1])}]"
            L.append(f"| {1 if st == 'stage1' else 2} | {k} | {ref} | {pct(r['slot_diff'])} | {tick(r['a_slot'])} | {ci} | "
                     f"{tick(r['b_select_mixed_lcb'])} | {pct(r['intent_diff'])} | {tick(r['c_intent'])} | "
                     f"{tick(r.get('d_crf')) if st == 'stage2' else '–'} | {tick(r['pass'])} |")
    L += ["", f"- **S\\*** = {res.get('S_star') or 'chưa chọn'}" + (f" ({res['S_star_why']})" if res.get("S_star_why") else ""),
          f"- **F** = {res.get('F') or 'chưa chọn'}" + (f" ({res['F_why']})" if res.get("F_why") else "")]
    L += [f"- Ghi chú: {n}" for n in res["notes"]]
    boots = [v for v in _BOOT.values() if v is not None]
    if boots:
        L += ["", "## 4. Mọi bootstrap đã chạy (paired theo câu, B = 10.000, seed 2024)", "",
              "| A | B | tập | seed | Δ (A − B) | KTC 95% |", "|---|---|---|---|---|---|"]
        for (a, b, st), v in _BOOT.items():
            if v is None:
                continue
            L.append(f"| {a} | {b} | {st} | {v['seeds'][0]}/{v['seeds'][1]} | {pct(v['diff'])} | "
                     f"[{pct(v['ci95'][0])}; {pct(v['ci95'][1])}] |")
    if pred:
        L += ["", "## 5. Dự đoán đặt trước D1–D5 (spec §4)", ""]
        for k, v in pred.items():
            L.append(f"- {k}: {'đúng' if v['holds'] else 'SAI'} — "
                     + json.dumps({x: y for x, y in v.items() if x != 'holds'}, ensure_ascii=False))
    if repro:
        L += ["", "## 6. R0-log so với R0 seed 42 (GĐ4)", "",
              f"- Số epoch {repro['epochs'][0]} vs {repro['epochs'][1]}; best {repro['best'][0]} vs {repro['best'][1]}; "
              f"giống hệt bit: {'có' if repro['identical'] else 'không, lệch từ epoch ' + str(repro['first_diff_epoch'])}",
              f"- Lệch tuyệt đối lớn nhất: " + ", ".join(f"{c} {v:.2e}" for c, v in repro["max_abs_diff"].items())]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- hình
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8, "savefig.dpi": 200, "svg.hashsalt": "p04",
        "lines.linewidth": 1.4, "axes.titlelocation": "left"})
    return plt


def save(fig, out, name):
    for ext in ("png", "svg"):
        kw = {"metadata": {"Date": None}} if ext == "svg" else {"metadata": {"Software": None}}
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", **kw)


def comma(ax, which="y"):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(f)


def col(rows, c):
    return np.array([float(r[c]) for r in rows])


def figures(fams, S, res, out, log):
    plt = setup_mpl()
    out.mkdir(parents=True, exist_ok=True)
    made = []
    keys = [k for k in RECIPES if k in fams and fams[k]]
    # H1: LR encoder theo bước + ΣLR CRF cộng dồn (lịch tính từ config, đã kiểm khớp train_steps.csv)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for k in keys:
        if k in ("R0-log", "E-clip"):
            continue
        r0 = fams[k][0]
        tr, nb = r0["tr"], r0["nb"]
        w, T = sched_of(tr, nb)
        n = max(r["steps_run"] for r in fams[k])
        t = np.arange(n)
        m = mult(t, w, T)
        a.plot(t + 1, 1e5 * peaks(tr)["encoder"] * m, color=COLOR[k], label=k)
        cum = np.cumsum(peaks(tr)["crf"] * m)
        b.plot(t + 1, cum, color=COLOR[k], label=k)
        for r in fams[k]:
            b.plot(r["steps_best"], cum[r["steps_best"] - 1], "o", ms=5, color=COLOR[k], mec="white", mew=1)
    a.set_title("(a) LR của encoder (lớp trên cùng) theo bước")
    a.set_xlabel("bước optimizer"); a.set_ylabel("LR (×10⁻⁵)"); comma(a)
    b.set_title("(b) ΣLR của CRF cộng dồn; chấm = best epoch")
    b.set_xlabel("bước optimizer"); b.set_ylabel("ΣLR (thang log)"); b.set_yscale("log"); b.set_ylim(1e-3, None)
    a.legend(loc="upper right"); comma(b)
    save(fig, out, "h1_lr_schedule"); plt.close(fig); made.append("h1_lr_schedule")
    # H2: select dev theo epoch
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k in keys:
        for i, r in enumerate(fams[k]):
            sel = 100 * col(r["log"], "select")
            ep = np.arange(1, len(sel) + 1)
            ax.plot(ep, sel, color=COLOR[k], lw=1.0, alpha=0.85, ls="--" if k == "R0-log" else "-",
                    label=k if i == 0 else None)
            ax.plot(r["best"], sel[r["best"] - 1], "o", ms=4.5, color=COLOR[k], mec="white", mew=1)
    ax.set_ylim(86, None); ax.set_xlabel("epoch"); ax.set_ylabel("select = (intent + Slot F1)/2, dev sạch (%)")
    ax.set_title("select trên dev theo epoch (mỗi đường một seed; chấm = best)")
    ax.legend(ncol=2); comma(ax)
    save(fig, out, "h2_select"); plt.close(fig); made.append("h2_select")
    # H3: CRF theo epoch (chỉ run có log P0-B)
    ck = [k for k in keys if "crf_bi" in fams[k][0]["log"][0]]
    if ck:
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
        for k in ck:
            for i, r in enumerate(fams[k]):
                ep = np.arange(1, r["n_epochs"] + 1)
                for ax, c in zip(axs, ("crf_max_abs", "crf_bi", "crf_invalid")):
                    ax.plot(ep, col(r["log"], c), color=COLOR[k], lw=1.0, ls="--" if k == "R0-log" else "-",
                            label=k if (i == 0 and ax is axs[0]) else None)
        axs[1].axhline(CRF_BI_MIN, color=INK2, lw=0.8, ls=(0, (2, 2)))
        axs[2].axhline(CRF_INVALID_MAX, color=INK2, lw=0.8, ls=(0, (2, 2)))
        for ax, t in zip(axs, ("(a) max|T|", "(b) T[B-X→I-X] trung bình", "(c) T sai luật trung bình")):
            ax.set_title(t); ax.set_xlabel("epoch"); comma(ax)
        axs[0].legend()
        fig.text(0, -0.04, "Đường đứt nét ở (b), (c): ngưỡng của điều kiện (d), +0,5 và −0,5.", fontsize=7, color=INK2)
        save(fig, out, "h3_crf"); plt.close(fig); made.append("h3_crf")
    # H4: grad-norm theo lớp (seed 42), heatmap
    hk = [k for k in ("R0-log", res.get("S_star"), "R4") if k and k in fams and "steps" in fams[k][0]]
    hk = list(dict.fromkeys(hk))
    if hk:
        from matplotlib.colors import LinearSegmentedColormap, LogNorm
        cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
        mats = []
        for k in hk:
            r = next((x for x in fams[k] if x["seed"] == 42), fams[k][0])
            lc = sorted(c for c in r["steps"][0] if c.startswith("gn_layer"))
            mats.append((k, r, col(r["steps"], "step"), np.array([col(r["steps"], c) for c in lc])))
        vmin = min(m[3][m[3] > 0].min() for m in mats); vmax = max(m[3].max() for m in mats)
        fig, axs = plt.subplots(1, len(mats), figsize=(4.2 * len(mats), 3.2), squeeze=False)
        for ax, (k, r, st, M) in zip(axs[0], mats):
            im = ax.imshow(M, aspect="auto", origin="lower", cmap=cmap, norm=LogNorm(vmin, vmax),
                           extent=[st[0], st[-1], -0.5, M.shape[0] - 0.5], interpolation="nearest")
            ax.set_title(f"{k} (seed {r['seed']})"); ax.set_xlabel("bước"); ax.set_ylabel("lớp"); ax.grid(False)
        fig.colorbar(im, ax=axs[0].tolist(), label="‖g‖ của lớp, trước clipping (log)")
        save(fig, out, "h4_layer_gradnorm"); plt.close(fig); made.append("h4_layer_gradnorm")
    # H5: ‖Δθ‖/‖θ‖ theo nhóm (seed 42), mỗi nhóm một ô
    uk = [k for k in keys if "steps" in fams[k][0] and "upd_crf" in fams[k][0]["steps"][0]]
    if uk:
        groups = ("embedding", "encoder", "head", "crf")
        fig, axs = plt.subplots(1, 4, figsize=(12, 3.1), sharey=True)
        for k in uk:
            r = next((x for x in fams[k] if x["seed"] == 42), fams[k][0])
            st = col(r["steps"], "step")
            for ax, g in zip(axs, groups):
                ax.plot(st, col(r["steps"], f"upd_{g}"), color=COLOR[k], lw=1.0, ls="--" if k == "R0-log" else "-",
                        label=k if ax is axs[0] else None)
        for ax, g in zip(axs, groups):
            ax.set_yscale("log"); ax.set_title(g); ax.set_xlabel("bước")
        axs[0].set_ylabel("‖Δθ‖ / ‖θ‖ (log)"); axs[0].legend()
        fig.text(0, -0.05, "Tỉ số phụ thuộc thang khởi tạo của ‖θ‖ (embedding khởi tạo lớn hơn encoder), xem p0b_results §3.",
                 fontsize=7, color=INK2)
        save(fig, out, "h5_update_ratio"); plt.close(fig); made.append("h5_update_ratio")
    # H6: E-clip so với F cùng seed
    F = res.get("F")
    if "E-clip" in fams and F and F in fams and "steps" in fams["E-clip"][0]:
        e = fams["E-clip"][0]
        f = next((x for x in fams[F] if x["seed"] == e["seed"] and "steps" in x), None)
        if f:
            fig, ax = plt.subplots(figsize=(6.5, 3.2))
            for k, r in ((F, f), ("E-clip", e)):
                ax.plot(col(r["steps"], "step"), col(r["steps"], "gn_total"), color=COLOR[k], lw=1.0,
                        label=f"{k} (clip 1,0)" if k == F else "E-clip (không clip)")
            ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (2, 2)))
            ax.set_yscale("log"); ax.set_xlabel("bước"); ax.set_ylabel("‖g‖ toàn mô hình, trước clipping (log)")
            ax.set_title(f"Grad-norm khi có và không clipping (seed {e['seed']})"); ax.legend()
            save(fig, out, "h6_eclip"); plt.close(fig); made.append("h6_eclip")
    log(f"hình: {made}")
    return made


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-boot", action="store_true", help="bỏ bootstrap (kiểm tra nhanh; không chọn được S*)")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--alias", nargs="*", default=[], help="KIỂM TRA CODE: R1=<config cũ> ...; ghi vào --out")
    ap.add_argument("--out", default=None, help="thư mục ghi (mặc định docs/); bắt buộc khi có --alias")
    args = ap.parse_args()
    cfg_of = dict(RECIPES)
    for a in args.alias:
        k, v = a.split("=")
        cfg_of[k] = v
    if args.alias and not args.out:
        raise SystemExit("--alias chỉ để kiểm tra code: phải có --out (không ghi vào docs/)")
    out = Path(args.out) if args.out else ROOT / "docs"
    out.mkdir(parents=True, exist_ok=True)
    msgs = []

    def log(s):
        print(s, flush=True); msgs.append(s)

    disc = discover(log)
    fams = {}
    for k, cfg in cfg_of.items():
        runs = []
        for seed, d in sorted(disc.get(cfg, [])):
            if not (d / "metrics.json").exists():
                log(f"[bỏ qua] {d.name}: chưa có metrics.json (run lỗi?)")
                continue
            runs.append(load_run(seed, d))
        if not runs:
            continue
        seeds = [r["seed"] for r in runs]
        if len(set(seeds)) != len(seeds):
            raise SystemExit(f"{k} ({cfg}): nhiều run cùng seed {seeds}; xử lý tay trước khi phân tích")
        fams[k] = runs
        log(f"{k:7s} {cfg:24s} seed {seeds}  " + " ".join(r["name"] for r in runs))
    S = {}
    for k, runs in fams.items():
        if k in SELECTABLE:
            if sorted(r["seed"] for r in runs) != list(SEEDS) or not all("suite" in r for r in runs):
                log(f"[chưa đủ] {k}: cần seed {SEEDS} có suite.json")
                continue
            names = sorted(Path(p.rstrip("/\\")).name for p in bs.run_dirs(cfg_of[k], "raw"))
            assert names == sorted(r["name"] for r in runs), (k, names)   # bootstrap dùng đúng các run này
        S[k] = summarize(runs)
    res = apply_rules(S, cfg_of, not args.no_boot, log)
    pred = predictions(S, res, cfg_of, not args.no_boot)
    for k in ("R1", "R2", "R3", "R4", "R5"):           # báo cáo thêm (không dùng để chọn)
        ref = "R0" if k in ("R1", "R2", "R3") else res.get("S_star")
        if k in S and ref in S and not args.no_boot:
            for st in ("orig", "mixed_0.3"):
                boot(k, ref, st, cfg_of)
    repro = r0log_repro(fams, log)
    made = [] if args.no_fig else figures(fams, S, res, out / ("fig/p04" if not args.alias else "fig"), log)
    js = {"recipes": cfg_of, "summary": S, "rules": res, "predictions": pred, "r0log_repro": repro,
          "bootstrap": [v for v in _BOOT.values() if v is not None], "figures": made, "log": msgs,
          "thresholds": {"slot": TOL_SLOT, "select_mixed_lcb": TOL_SEL_LCB, "intent": TOL_INTENT,
                         "crf_bi_min": CRF_BI_MIN, "crf_invalid_max": CRF_INVALID_MAX}}
    (out / "p04_results.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (out / "p04_tables.md").write_text(tables(S, res, pred, repro), encoding="utf-8")
    print(f"ghi {out / 'p04_results.json'}, {out / 'p04_tables.md'}")


if __name__ == "__main__":
    main()
