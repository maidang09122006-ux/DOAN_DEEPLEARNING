"""GĐ4: gom mọi run (Kaggle + local) theo cấu hình, in mean ± std qua seed trên dev (std mẫu, chia n − 1, như mọi bảng khác).
Chạy: python -I -X utf8 scripts/summarize_gd4.py
"""
import glob, json, os, re, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from swap_lennorm import lennorm  # noqa: E402

RUNS = glob.glob(str(ROOT / "experiments/runs/*/")) + glob.glob(str(ROOT / "experiments/kaggle/*/unz/runs/*/"))
GROUPS = {  # tên nhóm -> tiền tố tên run
    "B2 gốc": "b2_xlmr_s", "B2 + nhiễu q0.5 (B)": "g4_b2_noise_q0.5_s",
    "B2 + thay giá trị p0.5 (A)": "g4_b2_sub_p0.5_s", "B2 + A + B": "g4_b2_sub0.5_noise0.5_s",
    "B3 gốc": "b3_phobert_s", "B3 + nhiễu q0.5": "g4_b3_noise_q0.5_s",
    "B1wd gốc": "b1_bilstm_wd_s", "B1wd + nhiễu q0.5": "g4_b1wd_noise_q0.5_s",
}
SETS = ["orig", "mixed_0.3", "nodiac_1.0", "telex_0.3", "vilex_1x", "vilex_3x"]

def f(x, m="slot_f1"): return 100 * x[m]
def ms(v): return "n/a" if not v else f"{st.mean(v):.1f}±{st.stdev(v):.1f}" + ("" if len(v) == 3 else f"(n={len(v)})") if len(v) > 1 else f"{v[0]:.1f}(n=1)"

def load(d, name):
    p = os.path.join(d, name)
    return json.load(open(p, encoding="utf-8"))["sets"] if os.path.exists(p) else {}

rows = {}
for g, pre in GROUPS.items():
    ds = sorted(d for d in RUNS if os.path.basename(d.rstrip("/\\")).startswith(pre) and re.search(r"_s4[234]_", d))
    cols = {s: [] for s in SETS}; norm = {s: [] for s in SETS}; ln = []; intent = []
    for d in ds:
        S = load(d, "suite.json"); S.update(load(d, "suite_vilex.json"))
        N = load(d, "suite_dev_norm.json"); N.update(load(d, "suite_dev_norm_vilex.json"))
        for s in SETS:
            if s in S: cols[s].append(f(S[s]))
            if s in N: norm[s].append(f(N[s]))
        if "orig" in S: intent.append(f(S["orig"], "intent_acc"))
        try: ln.append(100 * lennorm(d)["unseen_ln"])
        except Exception: pass
    rows[g] = (len(ds), cols, norm, ln, intent)

print("Slot F1 dev, mean±std (sau chuẩn hóa-trước nằm trong ngoặc, nếu có)\n")
print("| Cấu hình | seed | Intent sạch | " + " | ".join(SETS) + " | recall swap-unseen (chuẩn hóa độ dài) |")
print("|" + "---|" * (4 + len(SETS)))
for g, (n, cols, norm, ln, intent) in rows.items():
    cells = [f"{ms(cols[s])}" + (f" ({ms(norm[s])})" if norm[s] else "") for s in SETS]
    print(f"| {g} | {n} | {ms(intent)} | " + " | ".join(cells) + f" | {ms(ln)} |")
