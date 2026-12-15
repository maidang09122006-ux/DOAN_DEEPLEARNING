"""P0-A3: ví dụ CRF / Viterbi trên câu dev thật cho chương 2, dùng trọng số thật của B1wd seed 42.

Spec: docs/spec_p0a_training_dynamics.md §8 (A3). Không train, không cần GPU, KHÔNG đọc file test.

Chạy:  python -I -X utf8 scripts/viterbi_example.py [--example-id ...] [--out docs/fig/arch] [--fmt png,svg]
Ra:    docs/viterbi_example.md (bảng số cho mục 2.2), docs/fig/arch/K4_viterbi_vi_du.{png,svg}
Mã thoát 1 nếu một kiểm tra không khớp.

Cách làm: chạy B1wd ở eval mode trên dev, lấy emission E (n × 109) và tham số CRF (start, end, trans).
  - Giải mã "argmax từng vị trí" (bỏ CRF) so với Viterbi: F1, số nhãn I- sai luật trên toàn dev.
  - Câu ví dụ: tính tay (float64, vòng lặp thuần) Viterbi rút gọn trên vài nhãn và forward algorithm
    đầy đủ 109 nhãn; đối chiếu với slu/crf.py. Đường tốt nhất luôn nằm trong tập rút gọn (đã kiểm tra),
    nên Viterbi rút gọn cho đúng đường của Viterbi đầy đủ.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import training_dynamics as td          # noqa: E402
import arch_figures as af               # noqa: E402

ROOT = td.ROOT
INK, INK2, GRID, COLOR = td.INK, td.INK2, td.GRID, td.COLOR
EXAMPLE_ID = "65cb0ac5b7e66e9bcbf47ad1"      # "tôi sẽ nấu bữa trưa": argmax O O O I-meal I-meal, Viterbi = gold
MORE_IDS = ["65cb1de5b7e66e9bcbf47b2e", "65cb11e1b7e66e9bcbf47af4", "659c3fdbff471bbe244b9909"]


def vn(x, nd=2):
    s = f"{x:.{nd}f}".replace(".", ",")
    return s.replace("-", "−")


def load_b1(run, train):
    from slu.data import Labels
    from slu.models.bilstm import BiLSTMJoint
    labels = Labels(train)
    m = BiLSTMJoint(run["cfg"], labels, train)
    m.load_state_dict({k: v.float() for k, v in td.torch_load(run["dir"] / "model.pt").items()})
    m.eval()
    return m, labels


def invalid_I(tags):
    return sum(1 for k, t in enumerate(tags)
               if t.startswith("I-") and (k == 0 or tags[k - 1] == "O" or tags[k - 1][2:] != t[2:]))


def dev_decode(m, labels, dev):
    import torch
    from slu.metrics import prf
    G, A, V, rows_out = [], [], [], {}
    with torch.no_grad():
        for i in range(0, len(dev), 64):
            rows = dev[i:i + 64]
            b = m.collate(m.featurize(rows))
            _, em, mk = m(b)
            vit = m.crf.decode(em, mk)
            am = em.argmax(-1)
            for j, r in enumerate(rows):
                n = len(r["tokens"])
                a = [labels.tags[k] for k in am[j, :n].tolist()]
                v = [labels.tags[k] for k in vit[j]]
                G.append(r["tags"]); A.append(a); V.append(v)
                rows_out[r["id"]] = (a, v)
    fixed = sum(v == g and a != g for g, a, v in zip(G, A, V))
    broken = sum(a == g and v != g for g, a, v in zip(G, A, V))
    return {"f1_argmax": 100 * prf(G, A)[2], "f1_viterbi": 100 * prf(G, V)[2],
            "inv_argmax": sum(invalid_I(a) for a in A), "inv_viterbi": sum(invalid_I(v) for v in V),
            "sent_diff": sum(a != v for a, v in zip(A, V)), "sent_fixed": fixed, "sent_broken": broken,
            "tok_diff": sum(sum(x != y for x, y in zip(a, v)) for a, v in zip(A, V)),
            "n_tok": sum(len(g) for g in G), "n_sent": len(G)}, rows_out


def example(m, labels, ex):
    """Mọi phép tính bằng float64 trên list Python, độc lập với slu/crf.py; rồi so với crf.py."""
    import torch
    b = m.collate(m.featurize([ex]))
    with torch.no_grad():
        _, em_t, mk = m(b)
        crf_path = m.crf.decode(em_t, mk)[0]
        crf_logZ = float(m.crf._logZ(em_t, mk)[0])
        gold_ids = torch.tensor([[labels.tag_id(t) for t in ex["tags"]]])
        crf_score_gold = float(m.crf._score(em_t, gold_ids, mk)[0])
    E = em_t[0].double().tolist()
    S, Ed = m.crf.start.double().tolist(), m.crf.end.double().tolist()
    T = m.crf.trans.double().tolist()
    n, K = len(E), len(S)

    def score(path):
        return S[path[0]] + sum(E[t][path[t]] for t in range(n)) + \
            sum(T[path[t - 1]][path[t]] for t in range(1, n)) + Ed[path[-1]]

    def lse(xs):
        mx = max(xs)
        return mx + math.log(sum(math.exp(x - mx) for x in xs))

    # forward algorithm đầy đủ K nhãn
    a = [S[j] + E[0][j] for j in range(K)]
    for t in range(1, n):
        a = [E[t][j] + lse([a[i] + T[i][j] for i in range(K)]) for j in range(K)]
    logZ = lse([a[j] + Ed[j] for j in range(K)])
    # Viterbi đầy đủ
    d, bp = [S[j] + E[0][j] for j in range(K)], []
    for t in range(1, n):
        cand = [max(range(K), key=lambda i: d[i] + T[i][j]) for j in range(K)]
        d = [E[t][j] + d[cand[j]] + T[cand[j]][j] for j in range(K)]
        bp.append(cand)
    last = max(range(K), key=lambda j: d[j] + Ed[j])
    full = [last]
    for c in reversed(bp):
        full.append(c[full[-1]])
    full = full[::-1]
    # tập rút gọn: O + B/I của các loại slot xuất hiện trong gold, argmax hoặc Viterbi
    argmax = [max(range(K), key=lambda j: E[t][j]) for t in range(n)]
    types = sorted({labels.tags[k][2:] for k in argmax + full if labels.tags[k] != "O"} |
                   {t[2:] for t in ex["tags"] if t != "O"})
    sub = [labels.tag_id("O")] + [labels.tag_id(p + s) for s in types for p in ("B-", "I-")]
    delta, back = [[S[j] + E[0][j] for j in sub]], []
    for t in range(1, n):
        row, brow = [], []
        for jj, j in enumerate(sub):
            ii = max(range(len(sub)), key=lambda q: delta[-1][q] + T[sub[q]][j])
            brow.append(ii)
            row.append(E[t][j] + delta[-1][ii] + T[sub[ii]][j])
        delta.append(row); back.append(brow)
    fin = [delta[-1][q] + Ed[sub[q]] for q in range(len(sub))]
    q = max(range(len(sub)), key=lambda q: fin[q])
    red = [q]
    for brow in reversed(back):
        red.append(brow[red[-1]])
    red = red[::-1]
    red_path = [sub[q] for q in red]
    rank = [sorted(range(K), key=lambda j: -E[t][j]) for t in range(n)]
    return {"E": E, "S": S, "End": Ed, "T": T, "n": n, "K": K, "sub": sub, "types": types,
            "delta": delta, "back": back, "fin": fin, "red_path": red_path, "full_path": full,
            "crf_path": crf_path, "argmax": argmax, "logZ": logZ, "crf_logZ": crf_logZ,
            "score_full": score(full), "score_argmax": score(argmax),
            "score_gold": score([labels.tag_id(t) for t in ex["tags"]]), "crf_score_gold": crf_score_gold,
            "p_full": math.exp(score(full) - logZ), "p_argmax": math.exp(score(argmax) - logZ),
            "best_in_sub_rank": [rank[t].index(full[t]) + 1 for t in range(n)],
            "n_paths": K ** n}


# ---------------------------------------------------------------- hình K4: lưới Viterbi rút gọn
def fig_k4(plt, ex, x, labels, out, fmts):
    sub, n = x["sub"], x["n"]
    names = [labels.tags[j] for j in sub]
    W = 7.0
    H = 1.05 + 0.62 * len(sub)
    fig, ax = af.canvas(plt, W, H, y0=-0.3)
    xs = [1.55 + 1.2 * t for t in range(n)]
    ys = {q: H - 0.85 - 0.62 * q for q in range(len(sub))}
    bw, bh = 0.86, 0.44
    on_path = {(t, sub.index(x["full_path"][t])) for t in range(n)}
    on_arg = {(t, sub.index(x["argmax"][t])) for t in range(n) if x["argmax"][t] in sub}
    for t, tok in enumerate(ex["tokens"]):
        af.txt(ax, xs[t], H - 0.35, tok, size=8.5, weight="bold")
    for q, nm in enumerate(names):
        af.txt(ax, xs[0] - bw / 2 - 0.12, ys[q], nm, size=7.5, ha="right")
    for t in range(1, n):                                   # mũi tên backpointer (đi từ i ở t-1 sang j ở t)
        for q in range(len(sub)):
            i = x["back"][t - 1][q]
            best = (t, q) in on_path and (t - 1, i) in on_path
            af.arr(ax, (xs[t - 1] + bw / 2, ys[i]), (xs[t] - bw / 2, ys[q]),
                   color=COLOR["B1"] if best else "#b3b3b3", lw=1.8 if best else 0.6, z=2 if not best else 3)
    for t in range(n):
        for q in range(len(sub)):
            j = sub[q]
            p, a = (t, q) in on_path, (t, q) in on_arg
            af.rbox(ax, xs[t] - bw / 2, ys[q] - bh / 2, bw, bh, fc=af.tint(COLOR["B1"], 0.18) if p else "#ffffff",
                    ec=COLOR["B1"] if p else INK2, lw=1.4 if p else 0.7, z=4)
            if a:
                af.rbox(ax, xs[t] - bw / 2 - 0.045, ys[q] - bh / 2 - 0.045, bw + 0.09, bh + 0.09, fc="none",
                        ec=INK, lw=0.8, ls=(0, (2, 1.5)), z=4.5)
            af.txt(ax, xs[t], ys[q] + 0.08, f"δ = {vn(x['delta'][t][q], 1)}", size=7.2,
                   weight="bold" if p else "normal")
            af.txt(ax, xs[t], ys[q] - 0.11, f"E = {vn(x['E'][t][j], 1)}", size=6.5, color=INK2)
    T, S = x["T"], x["S"]
    o = labels.tag_id("O")
    ty = x["types"][0]
    bi, ii = labels.tag_id("B-" + ty), labels.tag_id("I-" + ty)
    k0 = next(t for t in range(n) if x["argmax"][t] != x["full_path"][t])     # vị trí đầu tiên CRF đổi nhãn
    lines = [
        f"Ô viền xanh + mũi tên đậm: đường Viterbi (= nhãn gold). Ô viền đứt: argmax emission từng vị trí, không dùng CRF. "
        "Mũi tên xám: backpointer.",
        "δ₁(j) = start(j) + E₁(j);   δₜ(j) = Eₜ(j) + maxᵢ [δₜ₋₁(i) + T(i, j)];   E = emission, T = điểm chuyển nhãn.",
        f"Điểm chuyển quyết định ở “{ex['tokens'][k0]}”: T(O → B-{ty}) = {vn(T[o][bi])}, T(O → I-{ty}) = {vn(T[o][ii])}; "
        f"sau đó T(B-{ty} → I-{ty}) = {vn(T[bi][ii])}.",
        f"Trọng số thật của B1wd seed 42. Chỉ vẽ {len(sub)} trên {x['K']} nhãn; Viterbi đầy đủ {x['K']} nhãn cho cùng "
        "đường (đã kiểm tra).",
    ]
    for k, s in enumerate(lines):
        af.txt(ax, 0.1, 0.36 - 0.17 * k, s, size=6.5, color=INK2, ha="left")
    td.save(fig, out, "K4_viterbi_vi_du", fmts)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--example-id", default=EXAMPLE_ID)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="docs/fig/arch")
    ap.add_argument("--fmt", default="png,svg")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    train = td.read_jsonl(ROOT / "data/processed/vnslu/train.jsonl")
    dev = td.read_jsonl(ROOT / "data/processed/vnslu/dev.jsonl")
    byid = {r["id"]: r for r in dev}
    ex = byid[a.example_id]
    fams, _ = td.load_runs(warn=lambda *_: None)
    run = af.run_dir(fams, "b1_bilstm_wd", a.seed)
    m, labels = load_b1(run, train)
    st, dec = dev_decode(m, labels, dev)
    x = example(m, labels, ex)
    metr = __import__("json").loads((run["dir"] / "metrics.json").read_text(encoding="utf-8"))["dev"]
    tg = lambda ids: [labels.tags[i] for i in ids]                       # noqa: E731

    checks = []

    def chk(name, ok, got=""):
        checks.append((name, bool(ok), got))

    chk("Viterbi dev F1 = slot_f1 trong metrics.json của run", abs(st["f1_viterbi"] - 100 * metr["slot_f1"]) < 1e-6,
        f"{st['f1_viterbi']:.4f} / {100 * metr['slot_f1']:.4f}")
    chk("Viterbi tự viết (đủ 109 nhãn) = crf.decode", x["full_path"] == x["crf_path"], tg(x["full_path"]))
    chk("Viterbi rút gọn = Viterbi đầy đủ", x["red_path"] == x["full_path"], tg(x["red_path"]))
    chk("Đường Viterbi = nhãn gold", tg(x["full_path"]) == ex["tags"])
    chk("Argmax từng vị trí ≠ gold (ví dụ có ý nghĩa)", tg(x["argmax"]) != ex["tags"], tg(x["argmax"]))
    chk("Forward tự viết: log Z = crf._logZ", abs(x["logZ"] - x["crf_logZ"]) < 1e-3, f"{x['logZ']:.4f} / {x['crf_logZ']:.4f}")
    chk("Điểm gold tự tính = crf._score", abs(x["score_gold"] - x["crf_score_gold"]) < 1e-3)
    chk("Điểm đường Viterbi ≥ điểm đường argmax", x["score_full"] >= x["score_argmax"])
    chk("Argmax và Viterbi nằm trong tập rút gọn", all(j in x["sub"] for j in x["argmax"] + x["full_path"]))
    chk("Số câu argmax ≠ Viterbi = sửa + làm hỏng + khác (nhất quán)", st["sent_diff"] >= st["sent_fixed"] + st["sent_broken"])
    chk("Các câu thêm (mục 3): Viterbi = gold, argmax ≠ gold",
        all(dec[i][1] == byid[i]["tags"] != dec[i][0] for i in MORE_IDS))

    plt = td.setup_mpl()
    plt.rcParams.update({"svg.hashsalt": "p0a3", "axes.grid": False})
    fig_k4(plt, ex, x, labels, out, a.fmt.split(","))

    # ---- md
    sub, n, names = x["sub"], x["n"], [labels.tags[j] for j in x["sub"]]
    L = ["# Ví dụ CRF / Viterbi trên câu dev thật (P0-A3)", "",
         "Sinh bởi `scripts/viterbi_example.py` từ trọng số B1wd seed 42 (eval mode). Không đọc file test.", "",
         "## 1. Bỏ CRF lúc giải mã thì sao? (toàn bộ dev, cùng một mô hình) [KC]", "",
         "Cùng emission E của B1wd; chỉ khác cách giải mã. Đây là **ablation lúc giải mã**, không phải huấn luyện lại "
         "mô hình không có CRF (emission đã được học chung với CRF).", "",
         "| Giải mã | Slot F1 dev | Nhãn I- sai luật IOB2 |", "|---|---|---|",
         f"| Argmax từng vị trí (bỏ CRF) | {vn(st['f1_argmax'])} | {st['inv_argmax']} |",
         f"| Viterbi (có CRF) | {vn(st['f1_viterbi'])} | {st['inv_viterbi']} |", "",
         f"- {st['sent_diff']}/{af.vn_int(st['n_sent'])} câu có kết quả khác nhau ({st['tok_diff']}/"
         f"{af.vn_int(st['n_tok'])} âm tiết).",
         f"- Viterbi sửa đúng {st['sent_fixed']} câu mà argmax sai; làm hỏng {st['sent_broken']} câu mà argmax đúng.", "",
         f"## 2. Câu ví dụ: “{' '.join(ex['tokens'])}” (id `{ex['id']}`)", "",
         f"- Gold: {' '.join(ex['tags'])}",
         f"- Argmax từng vị trí: {' '.join(tg(x['argmax']))}  ← nhãn I- đứng sau O, sai luật IOB2",
         f"- Viterbi: {' '.join(tg(x['full_path']))}  ← trùng gold", "",
         f"Số đường nhãn có thể: {x['K']}^{n} ≈ {x['n_paths']:.1e}. Forward/Viterbi chỉ cần cỡ n·K² = "
         f"{af.vn_int(n * x['K'] ** 2)} phép cộng.", "",
         "### 2a. Emission E (điểm của Linear 256 → 109) trên các nhãn liên quan", "",
         "| Nhãn | " + " | ".join(ex["tokens"]) + " |", "|---|" + "---|" * n]
    for q, j in enumerate(sub):
        L.append(f"| {names[q]} | " + " | ".join(vn(x["E"][t][j]) for t in range(n)) + " |")
    L += ["", "Thứ hạng của nhãn Viterbi trong 109 emission tại từng vị trí: "
          + ", ".join(str(r) for r in x["best_in_sub_rank"]) + " (1 = cao nhất).", "",
          "### 2b. Tham số CRF trên các nhãn liên quan", "",
          "| Từ \\ sang | " + " | ".join(names) + " | end |", "|---|" + "---|" * (len(sub) + 1)]
    for q, i in enumerate(sub):
        L.append(f"| {names[q]} | " + " | ".join(vn(x["T"][i][j]) for j in sub) + f" | {vn(x['End'][i])} |")
    L.append("| start | " + " | ".join(vn(x["S"][j]) for j in sub) + " | |")
    L += ["", "### 2c. Bảng Viterbi δₜ(j) và backpointer (trong ngoặc: nhãn tốt nhất ở bước trước)", "",
          "| Nhãn | " + " | ".join(f"t = {t + 1} ({tok})" for t, tok in enumerate(ex["tokens"])) + " | δₙ + end |",
          "|---|" + "---|" * (n + 1)]
    for q in range(len(sub)):
        cells = [vn(x["delta"][0][q])] + [f"{vn(x['delta'][t][q])} ({names[x['back'][t - 1][q]]})" for t in range(1, n)]
        L.append(f"| {names[q]} | " + " | ".join(cells) + f" | {vn(x['fin'][q])} |")
    L += ["", "### 2d. Điểm và xác suất (forward algorithm trên đủ 109 nhãn)", "",
          "| Đường | Điểm s(x, y) | p(y \\| x) = exp(s − log Z) |", "|---|---|---|",
          f"| Viterbi = gold | {vn(x['score_full'])} | {vn(x['p_full'], 4)} |",
          f"| Argmax từng vị trí | {vn(x['score_argmax'])} | {x['p_argmax']:.1e} |",
          f"| log Z | {vn(x['logZ'])} | |", "",
          "## 3. Thêm vài câu dev mà Viterbi sửa được", "", "| Câu | Argmax | Viterbi (= gold) |", "|---|---|---|"]
    for i in MORE_IDS:
        r = byid[i]
        am, vt = dec[i]
        L.append(f"| {' '.join(r['tokens'])} | {' '.join(am)} | {' '.join(vt)} |")
    bad = [c for c in checks if not c[1]]
    L += ["", "## Kiểm tra", "", "| Kiểm tra | Đạt | Ghi chú |", "|---|---|---|"]
    L += [f"| {nm} | {'✓' if ok else '✗'} | {got} |" for nm, ok, got in checks]
    L += ["", f"**{len(checks) - len(bad)}/{len(checks)} kiểm tra đạt.**", ""]
    (ROOT / "docs/viterbi_example.md").write_text("\n".join(L), encoding="utf-8")
    for nm, ok, got in checks:
        print(("OK  " if ok else "SAI ") + nm, "" if ok else got)
    print(f"{len(checks) - len(bad)}/{len(checks)} kiểm tra đạt")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
